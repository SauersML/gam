//! Does the basis of a smooth reach the function it was asked to fit?
//!
//! A fit whose basis is too small converges and certifies like any other. What gives it away
//! is that its residuals still carry structure in the smooth's own covariates (#2774). The
//! test takes a finer set of functions of those covariates, the enrichment `Z`, and refers
//! the score of `γ = 0` in `η = Xβ + Zγ` at the fitted `β̂` to its null law.
//!
//! Other signs say less. A basis can be far too small while its effective dimension is well
//! below its size, because the penalty binds as well; and a comparison of neighbouring
//! residuals (`k.index`) is blind to a missing part that is small beside the noise of one
//! row. On the model that prompted this test, with 16 covariates, 24 centers and a binary
//! response, 65% of the penalized dimensions were in use, the neighbour index had p = 0.43
//! and the score p = 1e-15.
//!
//! # The statistic
//!
//! Let `s` be the working score of the rows with `Var(s) = φ·W_F`, and `W_H` the weights of
//! the fit's Hessian. The part of the enrichment that the design cannot represent is
//!
//! ```text
//! Z̃ = Z − X G⁻ XᵀW_H Z,     G = XᵀW_H X,
//! ```
//!
//! and since `Z̃ᵀW_H X = 0`,
//!
//! ```text
//! U = Z̃ᵀs(β̂) = Z̃ᵀs(β) − Z̃ᵀW_H X(β̂ − β) = Z̃ᵀs(β).
//! ```
//!
//! So it does not matter how `β̂` was found. The bias of a penalty, or the adjustment of a
//! Firth fit, moves it within the span of `X` and drops out. This is why `G` has no penalty:
//! with the penalized Hessian in its place the statistic would report that the penalty
//! shrinks something, which is always true and says nothing about the basis.
//!
//! `Q = Uᵀ(Z̃ᵀW_F Z̃)⁻U` is `φ·χ²_r` for the `r` directions of the enrichment that are new.
//! An estimated `φ` comes from the residual `D′`, on `ν` degrees of freedom, of the
//! UNPENALIZED fit to the same rows. The penalized residual is inflated by the shrinkage and
//! not independent of `U`. Then
//!
//! ```text
//! F = (Q/r) / ((D′ − Q)/(ν − r))
//! ```
//!
//! is the classical test of added variables, exact for a Gaussian response.
//!
//! All of this holds on any fixed subset of the rows, so a caller can bound the cost, and
//! fewer rows cost nothing but power.
//!
//! # Binomial and Poisson responses
//!
//! There `χ²_r` is wrong at the order `r/n`: at n = 200 with 24 directions the size at the 5%
//! level was 3.0% for a binomial response. With a canonical link the nuisance can be removed
//! exactly, because `Xᵀ(w∘y)` is sufficient for `β`: the law of the data given it does not
//! depend on `β`, and everything computed from the unpenalized null fit `μ̃` is a constant
//! under it. The score `u = Lᵀw(y − μ̃)`, with `L` the whitened `Z̃`, is referred to its
//! conditional law, expanded to the order that `χ²_r` misses. With `W₁`, `W₂` the third and
//! fourth cumulants of the rows, `H = X G⁻ Xᵀ`, `h = diag H` and `A = LLᵀ`,
//!
//! ```text
//! E[u]   = δ = −½ Lᵀ(W₁∘h)
//! Cov[u] = Σ = I − ½(D₁ − D₂ − D₃),     D₁ = Lᵀdiag(W₂∘h)L,
//!              D₂ = Lᵀdiag(W₁∘H(W₁∘h))L,   D₃ = (W₁∘L)ᵀ(H∘H)(W₁∘L)
//! K₄     = Σ W₂A_nn² − 2Σ W₁ₙW₁ₘA_nm²H_nm − (W₁∘diag A)ᵀH(W₁∘diag A)
//! ```
//!
//! `T = (u − δ)ᵀΣ⁻¹(u − δ)` has mean `r` and variance `2r + K₄` to this order, and so has
//! `c·χ²_{r/c}` with `c = 1 + K₄/(2r)`. Over 10,000 data sets the binomial sizes at 10, 5 and
//! 1% were 9.7, 4.9 and 0.94%.
//!
//! The expansion is in the leverage of a row times its standardized cumulants, which grow
//! where `μ̃` is near a boundary. Where it fails, `Σ` is not positive definite or `c ≤ 0`, and
//! the test says so instead of giving a number. That is rare in the case above (0.5% of the
//! data sets), but with 28 to 34 expected events in 200 rows it happens in two thirds, and
//! the Poisson p-values that remain are conservative (3.0% at the 5% level). Prior weights
//! are read as counts. Designs with hundreds of columns have not been measured.
//!
//! # Finer columns on cells
//!
//! The test holds for every `Z` that does not depend on the response, so also for one with a single
//! value, times a factor of the row, on each of `m` cells of the rows. That is `Z = P·V` with `m`
//! rows in `V`, and all the statistic reads of it are the sums `PᵀW_H X`, `PᵀW_F P` and `Pᵀs` over
//! the cells. A row is then read once for each column of the design, and not for each pair of
//! columns of the enrichment.
//!
//! The columns of the smooth have no steps, so the design cannot represent those of `Z`, and a step
//! is no lack of fit. The alternative is therefore what `V` has beside the averages of the smooth's
//! own columns over the cells and beside a constant for each of its curves. Any choice of `V` is
//! allowed, and in equal weights a `P·V` with `V` orthogonal to these averages is orthogonal to the
//! columns themselves. A constant says nothing about how fine a smooth is, and a smooth that sums to
//! zero has none. Left in `V` it is so much longer than the shortest waves that they pass for its
//! rounding: with 48 columns against 192 finer ones, 21 directions were left of 185.
//!
//! # What a rejection says
//!
//! There is signal in the smooth's covariates outside the span of its basis. It does not say
//! how much that signal matters for the quantity of interest.

use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerCholesky, fast_ab, fast_ata, fast_atb, fast_atv, fast_av, fast_xt_diag_x, fast_xt_diag_y,
    strict_symmetric_eigh,
};
use gam_linalg::matrix::{DesignMatrix, LinearOperator, SparseDesignMatrix, symmetrize};
use gam_linalg::roundoff::{SymmetricAssembly, accumulation_growth};
use gam_linalg::triangular::forward_substitution_lower_matrix;
use gam_math::probability::{chi_square_sf, fisher_snedecor_sf};
use gam_runtime::parallel::fan_out;
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// The outcome of [`NullModel::test`].
#[derive(Debug, Clone, PartialEq)]
pub struct BasisAdequacyResult {
    /// The score statistic in units of the dispersion. Its null mean is about `rank`.
    pub statistic: f64,
    /// How many directions of the enrichment are new to the design.
    pub rank: usize,
    pub p_value: f64,
}

/// Why [`NullModel::test`] gives no p-value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The design represents the whole enrichment, or no residual is left for the scale.
    NoTest,
    /// The expansion of the conditional law does not hold for this enrichment.
    OutsideExpansion,
}

/// An exponential family with its canonical link, for which `Xᵀ(w∘y)` is sufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalExponentialFamily {
    /// The response is a proportion and the prior weight its number of trials.
    BinomialLogit,
    /// The response is a count.
    PoissonLog,
}

/// The cumulant function `b(η)` of one unit of weight and its first four derivatives.
struct UnitCumulants {
    log_partition: f64,
    mean: f64,
    variance: f64,
    third: f64,
    fourth: f64,
}

impl CanonicalExponentialFamily {
    fn cumulants(self, eta: f64) -> UnitCumulants {
        match self {
            Self::BinomialLogit => {
                // From `e^{−|η|}`, so that nothing cancels where a separated row puts `μ`
                // next to one. `1 − 2μ = −tanh(η/2)`.
                let decay = (-eta.abs()).exp();
                let variance = decay / (1.0 + decay).powi(2);
                UnitCumulants {
                    log_partition: eta.max(0.0) + decay.ln_1p(),
                    mean: (if eta >= 0.0 { 1.0 } else { decay }) / (1.0 + decay),
                    variance,
                    third: -variance * (0.5 * eta).tanh(),
                    fourth: variance * (1.0 - 6.0 * variance),
                }
            }
            Self::PoissonLog => {
                let mean = eta.exp();
                UnitCumulants {
                    log_partition: mean,
                    mean,
                    variance: mean,
                    third: mean,
                    fourth: mean,
                }
            }
        }
    }

    fn admits(self, response: f64) -> bool {
        response >= 0.0
            && match self {
                Self::BinomialLogit => response <= 1.0,
                Self::PoissonLog => response.is_finite(),
            }
    }
}

/// The law the score is referred to.
enum Reference {
    Known { dispersion: f64 },
    /// The unpenalized residual `D′` and its degrees of freedom.
    Estimated { sum: f64, df: f64 },
    /// The third and fourth cumulants of the rows, for the conditional law.
    Conditional { third: Array1<f64>, fourth: Array1<f64> },
}

impl Reference {
    /// The statistic of a whitened score and its tail probability, for a law that reads nothing
    /// else.
    fn tail(&self, score: &Array1<f64>) -> Option<(f64, f64)> {
        let (quadratic, rank) = (score.dot(score), score.len() as f64);
        match self {
            Self::Known { dispersion } => {
                let statistic = quadratic / dispersion;
                Some((statistic, chi_square_sf(statistic, rank)))
            }
            Self::Estimated { sum, df } => {
                let (sum, df) = (sum - quadratic, df - rank);
                let statistic = quadratic / (sum / df);
                (sum > 0.0 && df > 0.0)
                    .then(|| (statistic, fisher_snedecor_sf(statistic / rank, rank, df)))
            }
            Self::Conditional { .. } => None,
        }
    }
}

/// Columns with one value, times a factor of the row, on each cell of the rows.
pub struct CellColumns {
    /// Rows and their factors, one cell after the other. A row is in one cell at most.
    pub members: Vec<(usize, f64)>,
    /// Where each cell ends in `members`.
    pub ends: Vec<usize>,
    /// A row for each cell.
    pub values: Array2<f64>,
    /// Where the cells of each curve end: a factor smooth has a curve for every level.
    pub curves: Vec<usize>,
}

impl CellColumns {
    /// A row of `width` sums for each cell, to which `add` adds each of its rows with its factor.
    fn sums(
        &self,
        width: usize,
        add: impl Fn(&mut ArrayViewMut1<'_, f64>, usize, f64) + Sync,
    ) -> Array2<f64> {
        let mut sums = Array2::<f64>::zeros((self.ends.len(), width));
        fan_out(|| {
            sums.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(cell, mut sum)| {
                let start = if cell == 0 { 0 } else { self.ends[cell - 1] };
                for &(row, factor) in &self.members[start..self.ends[cell]] {
                    add(&mut sum, row, factor);
                }
            });
        });
        sums
    }

    fn on_rows(&self, rows: usize) -> Array2<f64> {
        let mut columns = Array2::<f64>::zeros((rows, self.values.ncols()));
        let mut start = 0;
        for (values, &end) in self.values.rows().into_iter().zip(&self.ends) {
            for &(row, factor) in &self.members[start..end] {
                columns.row_mut(row).scaled_add(factor, &values);
            }
            start = end;
        }
        columns
    }
}

/// The design on the rows of the test.
pub enum DesignRows {
    Dense(Array2<f64>),
    /// With so many zeros that the products over the others cost less.
    Sparse(SparseDesignMatrix),
}

impl DesignRows {
    /// The rows `rows`, in increasing order, of a design in any storage. `None` if one of them is
    /// missing or not finite.
    pub fn of(design: &DesignMatrix, rows: &[usize]) -> Option<Self> {
        // A term takes one projection from a whitened design and about three from a sparse one, and
        // a product over single entries has about a fifth of the speed of a dense one.
        const ENTRIES_PER_NONZERO: usize = 16;
        match design.as_sparse() {
            Some(sparse) if sparse.val().len() * ENTRIES_PER_NONZERO < sparse.nrows() * sparse.ncols() => {
                let sparse = sparse.select_rows(rows).ok()?;
                sparse.val().iter().all(|value| value.is_finite()).then_some(Self::Sparse(sparse))
            }
            _ => gather_design_rows(design, rows).map(Self::Dense),
        }
    }
}

/// What the design represents on the rows of the test, in the metric of `W_H`. Every product with
/// `G⁻ = R·Rᵀ` goes through it.
enum Span {
    /// `X̄ = X·R` with `X̄ᵀW_H X̄ = I`, and `X = X̄·coordinates`.
    Whitened { design: Array2<f64>, coordinates: Array2<f64> },
    /// `X` and `R` apart: of `X̄` no entry is zero.
    Sparse { design: SparseDesignMatrix, root: Array2<f64> },
}

impl Span {
    /// `None` for a design without columns too. The second pass removes the rounding of a nearly
    /// singular Gram matrix.
    fn of_dense(design: Array2<f64>, weights: &Array1<f64>) -> Option<Self> {
        if design.ncols() == 0 {
            return None;
        }
        let (design, first) = whiten(design, weights)?;
        let (design, second) = whiten(design, weights)?;
        Some(Self::Whitened { design, coordinates: fast_ab(&second, &first) })
    }

    fn rank(&self) -> usize {
        match self {
            Self::Whitened { design, .. } => design.ncols(),
            Self::Sparse { root, .. } => root.ncols(),
        }
    }

    /// `Z ← Z − X G⁻ XᵀW_H Z`, for `W_H = weights`.
    fn remove_from(&self, columns: &mut Array2<f64>, weights: &Array1<f64>) -> Option<()> {
        match self {
            Self::Whitened { design, .. } => {
                let represented = fast_xt_diag_y(design, weights, columns);
                add_product(columns, -1.0, design, &represented);
                Some(())
            }
            Self::Sparse { design, root } => remove_sparse_span(design, root, columns, weights),
        }
    }

    /// `PᵀW·X̄`, or `PᵀW·X` where the two are apart, for `W = weights`.
    fn cell_sums(&self, cells: &CellColumns, weights: &Array1<f64>) -> Array2<f64> {
        match self {
            Self::Whitened { design, .. } => cells.sums(design.ncols(), |sum, row, factor| {
                sum.scaled_add(weights[row] * factor, &design.row(row));
            }),
            Self::Sparse { design, .. } => cells.sums(design.ncols(), |sum, row, factor| {
                let (columns, values) = design.stored_row(row);
                for (&column, &value) in columns.iter().zip(values) {
                    sum[column] += weights[row] * factor * value;
                }
            }),
        }
    }

    /// The columns `own` of `PᵀW·X`, from [`Span::cell_sums`].
    fn own_sums(&self, sums: &Array2<f64>, own: Range<usize>) -> Array2<f64> {
        match self {
            Self::Whitened { coordinates, .. } => fast_ab(sums, &coordinates.slice(s![.., own])),
            Self::Sparse { .. } => sums.slice(s![.., own]).to_owned(),
        }
    }

    /// `X̄ᵀW·P·V`, from [`Span::cell_sums`].
    fn along(&self, sums: &Array2<f64>, values: &Array2<f64>) -> Array2<f64> {
        let products = fast_atb(sums, values);
        match self {
            Self::Whitened { .. } => products,
            Self::Sparse { root, .. } => fast_atb(root, &products),
        }
    }

    /// `X̄ᵀ·v`.
    fn explained(&self, vector: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Whitened { design, .. } => fast_atv(design, vector),
            Self::Sparse { design, root } => {
                fast_atv(root, &DesignMatrix::Sparse(design.clone()).apply_transpose(vector))
            }
        }
    }

    /// `X̄ᵀW·X̄`.
    fn gram(&self, weights: &Array1<f64>) -> Option<Array2<f64>> {
        match self {
            Self::Whitened { design, .. } => Some(fast_xt_diag_x(design, weights)),
            Self::Sparse { design, root } => {
                let gram = DesignMatrix::Sparse(design.clone()).diag_xtw_x(weights).ok()?;
                Some(fast_atb(root, &fast_ab(&gram, root)))
            }
        }
    }
}

/// `Z ← Z − X R RᵀXᵀW Z` for a `root` `R` with `R·Rᵀ` the pseudo-inverse of `XᵀWX`.
///
/// Where `XᵀWX` is nearly singular the rounding of `R` leaves some of what `X` represents behind.
/// It is removed again until it is rounding itself, or no longer falls by half.
fn remove_sparse_span(
    design: &SparseDesignMatrix,
    root: &Array2<f64>,
    columns: &mut Array2<f64>,
    weights: &Array1<f64>,
) -> Option<()> {
    let rounding = accumulation_growth(columns.nrows());
    let mut whole: Option<Array1<f64>> = None;
    let mut left = f64::INFINITY;
    loop {
        let represented = fast_atb(root, &design.xt_diag_y(weights, columns).ok()?);
        design.subtract_product(&fast_ab(root, &represented), columns).ok()?;
        let lengths = represented.map_axis(Axis(0), |column| column.dot(&column).sqrt());
        let whole = whole.get_or_insert_with(|| lengths.clone());
        let share = lengths
            .iter()
            .zip(whole.iter())
            .map(|(part, &whole)| if whole > 0.0 { part / whole } else { 0.0 })
            .fold(0.0, f64::max);
        if share <= rounding || share > 0.5 * left {
            return Some(());
        }
        left = share;
    }
}

/// The fitted model on the rows of the test: what every smooth of it is tested against.
pub struct NullModel {
    span: Span,
    /// `W_H`.
    curvature: Array1<f64>,
    /// `W_F`.
    variance: Array1<f64>,
    score: Array1<f64>,
    /// `X̄ᵀs`.
    explained: Array1<f64>,
    /// `X̄ᵀW_F X̄`, or `None` where it is `I` because `W_F = W_H`.
    spread: Option<Array2<f64>>,
    reference: Reference,
}

impl NullModel {
    fn new(
        span: Span,
        curvature: Array1<f64>,
        variance: Array1<f64>,
        score: Array1<f64>,
        reference: Reference,
    ) -> Option<Self> {
        let spread = if curvature == variance { None } else { Some(span.gram(&variance)?) };
        let explained = span.explained(&score);
        Some(Self { span, curvature, variance, score, explained, spread, reference })
    }

    /// The model at its penalized fit, for a score that is Gaussian or nearly so. The
    /// dispersion is estimated if it is `None`. Returns `None` if the design is zero in its
    /// weights, or if it leaves no residual to estimate the dispersion from.
    pub fn at_fit(
        design: DesignRows,
        curvature: Array1<f64>,
        variance: Array1<f64>,
        score: Array1<f64>,
        dispersion: Option<f64>,
    ) -> Option<Self> {
        let span = match design {
            DesignRows::Dense(design) => Span::of_dense(design, &curvature)?,
            DesignRows::Sparse(design) => {
                let root = sparse_whitening(&design, &curvature)?;
                Span::Sparse { design, root }
            }
        };
        let reference = match dispersion {
            Some(dispersion) => Reference::Known { dispersion },
            None => unpenalized_residual(&span, &curvature, &variance, &score)?,
        };
        Self::new(span, curvature, variance, score, reference)
    }

    /// The unpenalized maximum likelihood fit of a canonical model, by Newton's method in
    /// `η` from `start`, which has to be the offset plus something in the span of the design.
    ///
    /// Each step has to lower the objective, so the loop ends: either the predicted decrease
    /// is inside the rounding of the objective, or the step no longer moves `η`, and then
    /// there is no fit. Under separation the weights of the separated rows go to zero, and
    /// what remains is the fit on the others. That is right for the conditional law, which
    /// fixes the responses of those rows.
    pub fn canonical(
        design: Array2<f64>,
        response: ArrayView1<'_, f64>,
        prior_weights: ArrayView1<'_, f64>,
        start: Array1<f64>,
        family: CanonicalExponentialFamily,
    ) -> Option<Self> {
        if !response.iter().all(|&y| family.admits(y)) {
            return None;
        }
        // The objective `Σ w(b(η) − yη)` and the sum of its terms' sizes.
        let objective = |eta: &Array1<f64>| -> Option<(f64, f64)> {
            let (mut value, mut size) = (0.0_f64, 0.0_f64);
            for ((&eta, &y), &weight) in eta.iter().zip(response).zip(prior_weights) {
                if weight > 0.0 {
                    let partition = weight * family.cumulants(eta).log_partition;
                    let linear = weight * y * eta;
                    value += partition - linear;
                    size += partition.abs() + linear.abs();
                }
            }
            (value.is_finite() && size.is_finite()).then_some((value, size))
        };
        let rounding = accumulation_growth(design.nrows() + design.ncols().pow(2));
        let mut eta = start;
        let (mut value, mut size) = objective(&eta)?;
        loop {
            let unit: Vec<UnitCumulants> = eta.iter().map(|&eta| family.cumulants(eta)).collect();
            let of_rows = |part: fn(&UnitCumulants) -> f64| -> Array1<f64> {
                unit.iter().zip(prior_weights).map(|(unit, &weight)| weight * part(unit)).collect()
            };
            let variance = of_rows(|unit| unit.variance);
            let score = &prior_weights * &response - of_rows(|unit| unit.mean);
            let root = whitening(&design, &variance)?;
            let gradient = fast_atv(&root, &fast_atv(&design, &score));
            let decrement = gradient.dot(&gradient);
            if decrement <= 2.0 * rounding * size {
                let reference = Reference::Conditional {
                    third: of_rows(|unit| unit.third),
                    fourth: of_rows(|unit| unit.fourth),
                };
                let span = Span::of_dense(design, &variance)?;
                return Self::new(span, variance.clone(), variance, score, reference);
            }
            let mut step = fast_av(&design, &fast_av(&root, &gradient));
            loop {
                let candidate = &eta + &step;
                if candidate == eta || !decrement.is_finite() {
                    return None;
                }
                if let Some(next) = objective(&candidate)
                    && next.0 < value
                {
                    (value, size) = next;
                    eta = candidate;
                    break;
                }
                step *= 0.5;
            }
        }
    }

    /// Test whether the rows carry structure along the columns of `enrichment` that the
    /// design cannot represent.
    pub fn test(&self, mut enrichment: Array2<f64>) -> Result<BasisAdequacyResult, Refusal> {
        let whole = fast_xt_diag_x(&enrichment, &self.variance);
        self.span.remove_from(&mut enrichment, &self.curvature).ok_or(Refusal::NoTest)?;
        let rest = fast_xt_diag_x(&enrichment, &self.variance);
        let directions = new_directions(&whole, &rest, self.span.rank()).ok_or(Refusal::NoTest)?;
        // The score has to meet `Z̃`, not `Z`: `(Z − Z̃)ᵀs` is what the penalty shrinks.
        let score = fast_atv(&directions, &fast_atv(&enrichment, &self.score));
        let law = match (&self.reference, &self.span) {
            // [`NullModel::canonical`] whitens the design: this law reads all of `X̄`.
            (Reference::Conditional { third, fourth }, Span::Whitened { design, .. }) => {
                let mut rows = Array2::zeros((enrichment.nrows(), directions.ncols()));
                add_product(&mut rows, 1.0, &enrichment, &directions);
                let law = conditional_law(design, &rows, &score, third, fourth);
                Some(law.ok_or(Refusal::OutsideExpansion)?)
            }
            (reference, _) => reference.tail(&score),
        };
        verdict(law, score.len())
    }

    /// [`NullModel::test`] for the smooth with the columns `own` of the design, against `finer`
    /// columns on cells of the rows.
    pub fn test_on_cells(
        &self,
        own: Range<usize>,
        finer: &CellColumns,
    ) -> Result<BasisAdequacyResult, Refusal> {
        if let Reference::Conditional { .. } = self.reference {
            // This law reads every row.
            return self.test(finer.on_rows(self.score.len()));
        }
        let score = self.score_on_cells(own, finer).ok_or(Refusal::NoTest)?;
        verdict(self.reference.tail(&score), score.len())
    }

    /// The score along what `finer` has beside the smooth's columns `own` and the whole design, in
    /// directions with the variance `φ` each.
    fn score_on_cells(&self, own: Range<usize>, finer: &CellColumns) -> Option<Array1<f64>> {
        let sums = finer.sums(2, |sum, row, factor| {
            sum[0] += self.variance[row] * factor * factor;
            sum[1] += self.score[row] * factor;
        });
        let (mass, score) = (sums.column(0).to_owned(), sums.column(1));
        let sums = self.span.cell_sums(finer, &self.variance);

        // What `finer` has beside the averages of the smooth's own columns and a constant for each
        // curve.
        let own = self.span.own_sums(&sums, own);
        let mut averages = Array2::<f64>::zeros((mass.len(), own.ncols() + finer.curves.len()));
        averages.slice_mut(s![.., ..own.ncols()]).assign(&own);
        for (mut average, &mass) in averages.rows_mut().into_iter().zip(&mass) {
            average.mapv_inplace(|sum| if mass > 0.0 { sum / mass } else { 0.0 });
        }
        let mut start = 0;
        for (curve, &end) in finer.curves.iter().enumerate() {
            averages.slice_mut(s![start..end, own.ncols() + curve]).fill(1.0);
            start = end;
        }
        let whole = fast_xt_diag_x(&finer.values, &mass);
        let width = averages.ncols();
        let mut values = finer.values.clone();
        Span::of_dense(averages, &mass)?.remove_from(&mut values, &mass)?;
        let rest = fast_xt_diag_x(&values, &mass);
        let directions = new_directions(&whole, &rest, width)?;
        // What follows is linear in the directions, so they are applied after the sums over the
        // cells.
        let along = |sums: &Array2<f64>| fast_ab(&self.span.along(sums, &values), &directions);

        // What the design represents of them, whose length in `W_F` is one each.
        let one = Array2::<f64>::eye(directions.ncols());
        let (represented, rest) = match &self.spread {
            None => {
                let represented = along(&sums);
                let rest = one - fast_ata(&represented);
                (represented, rest)
            }
            Some(spread) => {
                let represented = along(&self.span.cell_sums(finer, &self.curvature));
                let crossed = fast_atb(&represented, &along(&sums));
                let squared = fast_atb(&represented, &fast_ab(spread, &represented));
                (represented, one - &crossed - crossed.t() + squared)
            }
        };
        // A rest is a difference of numbers near one. One that has lost half of its digits is no
        // direction of its own.
        let (shares, rotation) = eigen(&rest)?;
        let root = scaled_vectors(&shares, &rotation, f64::EPSILON.sqrt())?;
        let score = fast_atv(&directions, &fast_atv(&values, &score))
            - fast_atv(&represented, &self.explained);
        Some(fast_atv(&root, &score))
    }
}

fn verdict(law: Option<(f64, f64)>, rank: usize) -> Result<BasisAdequacyResult, Refusal> {
    law.filter(|(statistic, p_value)| statistic.is_finite() && p_value.is_finite())
        .map(|(statistic, p_value)| BasisAdequacyResult { statistic, rank, p_value })
        .ok_or(Refusal::NoTest)
}

/// `T` and its tail probability in the conditional law of the module's header, for
/// `L = rows` and `u = score`.
fn conditional_law(
    design: &Array2<f64>,
    rows: &Array2<f64>,
    score: &Array1<f64>,
    third: &Array1<f64>,
    fourth: &Array1<f64>,
) -> Option<(f64, f64)> {
    let squared_lengths = |matrix: &Array2<f64>| -> Array1<f64> {
        matrix.rows().into_iter().map(|row| row.dot(&row)).collect()
    };
    let leverage = squared_lengths(design);
    let skewed = third * &leverage;
    let smoothed = fast_av(design, &fast_atv(design, &skewed));
    let (n, p, r) = (rows.nrows(), design.ncols(), rows.ncols());
    let (coupling, squares) = if n * (p + 2 * r) < p * r * (p / 2 + r) {
        couple_rows(design, rows, third)
    } else {
        couple_columns(design, rows, third)
    };
    let excess =
        fast_xt_diag_x(rows, &(fourth * &leverage - third * &smoothed)) - coupling;
    let lengths = squared_lengths(rows);
    let shared = fast_atv(design, &(third * &lengths));
    let kurtosis =
        (fourth * &lengths).dot(&lengths) - shared.dot(&shared) - 2.0 * squares;

    let rank = score.len() as f64;
    let covariance = Array2::<f64>::eye(score.len()) - 0.5 * excess;
    let factor = symmetrize(&covariance).cholesky(Side::Lower).ok()?;
    let centered = score + &(0.5 * fast_atv(rows, &skewed));
    let statistic = centered.dot(&factor.solvevec(&centered));
    let scale = 1.0 + kurtosis / (2.0 * rank);
    (scale > 0.0).then(|| (statistic, chi_square_sf(statistic / scale, rank / scale)))
}

/// `target += factor·left·right`, a block of rows on each thread. The smooths of a model are
/// tested side by side, where one product over all threads would wait for the other tests, and
/// `target` is in memory once.
fn add_product(target: &mut Array2<f64>, factor: f64, left: &Array2<f64>, right: &Array2<f64>) {
    const ROW_BLOCK: usize = 512;
    fan_out(|| {
        target
            .axis_chunks_iter_mut(Axis(0), ROW_BLOCK)
            .into_par_iter()
            .zip(left.axis_chunks_iter(Axis(0), ROW_BLOCK).into_par_iter())
            .for_each(|(mut target, left)| target.scaled_add(factor, &fast_ab(&left, right)));
    });
}

/// `D₃ = (W₁∘L)ᵀ(H∘H)(W₁∘L)` and `Σ W₁ₙW₁ₘA_nm²H_nm` of the module's header, with `H = X̄X̄ᵀ`,
/// `L = rows` and `A = LLᵀ`, summed over the columns of `X̄`.
fn couple_columns(
    design: &Array2<f64>,
    rows: &Array2<f64>,
    third: &Array1<f64>,
) -> (Array2<f64>, f64) {
    let mut coupling = Array2::<f64>::zeros((rows.ncols(), rows.ncols()));
    let mut squares = 0.0_f64;
    for (j, column) in design.columns().into_iter().enumerate() {
        let weight = third * &column;
        let skew = fast_xt_diag_x(rows, &weight);
        squares += skew.iter().map(|value| value * value).sum::<f64>();
        // The later columns stand for both orders of a pair, the column itself for one.
        let pair = fast_xt_diag_y(&design.slice(s![.., j..]), &weight, rows);
        coupling.scaled_add(2.0, &fast_ata(&pair));
        let own = pair.slice(s![..1, ..]);
        coupling -= &own.t().dot(&own);
    }
    (coupling, squares)
}

/// The sums of [`couple_columns`] over the pairs of rows, a block of rows on each thread: the
/// cheaper way for a wide design on few rows.
fn couple_rows(
    design: &Array2<f64>,
    rows: &Array2<f64>,
    third: &Array1<f64>,
) -> (Array2<f64>, f64) {
    const ROW_BLOCK: usize = 64;
    let skewed = rows * &third.view().insert_axis(Axis(1));
    let parts: Vec<(Array2<f64>, f64)> = fan_out(|| {
        (0..rows.nrows())
            .into_par_iter()
            .step_by(ROW_BLOCK)
            .map(|start| {
                let block = s![start..(start + ROW_BLOCK).min(rows.nrows()), ..];
                let mut leverage = fast_ab(&design.slice(block), &design.t());
                let products = fast_ab(&skewed.slice(block), &rows.t());
                let own = fast_ab(&rows.slice(block), &skewed.t());
                let mut squares = 0.0_f64;
                ndarray::Zip::from(&leverage)
                    .and(&products)
                    .and(&own)
                    .for_each(|leverage, left, right| squares += leverage * left * right);
                leverage.mapv_inplace(|value| value * value);
                (fast_ab(&skewed.slice(block).t(), &fast_ab(&leverage, &skewed)), squares)
            })
            .collect()
    });
    let mut coupling = Array2::<f64>::zeros((rows.ncols(), rows.ncols()));
    let mut squares = 0.0_f64;
    for (part, part_squares) in &parts {
        coupling += part;
        squares += part_squares;
    }
    (coupling, squares)
}

/// `D′` and `ν`: the residual of `e = W_F^(−½)s` on `W_F^(−½)W_H X`. A row without score
/// variance has no such residual, and if it carries a score or a curvature there is none.
fn unpenalized_residual(
    span: &Span,
    curvature: &Array1<f64>,
    variance: &Array1<f64>,
    score: &Array1<f64>,
) -> Option<Reference> {
    let mut ratio = Array1::<f64>::zeros(score.len());
    let (mut total, mut rows) = (0.0_f64, 0_usize);
    for row in 0..score.len() {
        if variance[row] > 0.0 {
            ratio[row] = curvature[row] / variance[row];
            total += score[row].powi(2) / variance[row];
            rows += 1;
        } else if curvature[row] != 0.0 || score[row] != 0.0 {
            return None;
        }
    }
    let weights = curvature * &ratio;
    let (sum, rank) = match span {
        Span::Whitened { design, .. } => {
            let root = whitening(design, &weights)?;
            let explained = fast_atv(&root, &fast_atv(design, &(&ratio * score)));
            (total - explained.dot(&explained), root.ncols())
        }
        Span::Sparse { design, root } => {
            // As the residual of `s/W_H` in the weights `W_H²/W_F`. The design does not reach a row
            // without curvature.
            let other = (weights != *curvature).then(|| sparse_whitening(design, &weights));
            let root = match &other {
                Some(other) => other.as_ref()?,
                None => root,
            };
            let mut residual = Array2::<f64>::zeros((score.len(), 1));
            let mut unreached = 0.0_f64;
            for row in 0..score.len() {
                if weights[row] > 0.0 {
                    residual[[row, 0]] = score[row] / curvature[row];
                } else if variance[row] > 0.0 {
                    unreached += score[row].powi(2) / variance[row];
                }
            }
            remove_sparse_span(design, root, &mut residual, &weights)?;
            let reached: f64 =
                residual.iter().zip(&weights).map(|(residual, weight)| weight * residual * residual).sum();
            (unreached + reached, root.ncols())
        }
    };
    let df = rows as f64 - rank as f64;
    (sum > 0.0 && df > 0.0).then_some(Reference::Estimated { sum, df })
}

/// `X̄ = X·R` for the [`whitening`] `R`, written over `X` a block of rows at a time: the design on
/// the rows of the test is in memory once. With it `C = RᵀXᵀWX`, for which `X = X̄·C`.
fn whiten(mut design: Array2<f64>, weights: &Array1<f64>) -> Option<(Array2<f64>, Array2<f64>)> {
    const ROW_BLOCK: usize = 1024;
    let gram = fast_xt_diag_x(&design, weights);
    let root = whitening_of(&gram)?;
    for mut rows in design.axis_chunks_iter_mut(Axis(0), ROW_BLOCK) {
        let whitened = fast_ab(&rows, &root);
        rows.slice_mut(s![.., ..root.ncols()]).assign(&whitened);
    }
    design.slice_collapse(s![.., ..root.ncols()]);
    design.iter().all(|value| value.is_finite()).then(|| (design, fast_atb(&root, &gram)))
}

/// `R` with `RᵀGR = I` for `G = XᵀWX`: as many columns as `G` has rank.
fn whitening(design: &Array2<f64>, weights: &Array1<f64>) -> Option<Array2<f64>> {
    whitening_of(&fast_xt_diag_x(design, weights))
}

/// [`whitening`] of a design with few nonzeros. The rounding of a singular Gram matrix can pass for
/// a direction of its own. `R` then has a column that `X` sends to rounding and not to unit
/// length, and it is no degree of freedom.
fn sparse_whitening(design: &SparseDesignMatrix, weights: &Array1<f64>) -> Option<Array2<f64>> {
    const COLUMN_BLOCK: usize = 64;
    let root = whitening_of(&DesignMatrix::Sparse(design.clone()).diag_xtw_x(weights).ok()?)?;
    let mut seen = Vec::with_capacity(root.ncols());
    for block in root.axis_chunks_iter(Axis(1), COLUMN_BLOCK) {
        let mut rows = Array2::zeros((design.nrows(), block.ncols()));
        design.subtract_product(&block.to_owned(), &mut rows).ok()?;
        seen.extend(weights.dot(&(&rows * &rows)).iter().map(|&length| length > 0.5));
    }
    let seen: Vec<usize> = (0..root.ncols()).filter(|&column| seen[column]).collect();
    (!seen.is_empty()).then(|| root.select(Axis(1), &seen))
}

fn whitening_of(gram: &Array2<f64>) -> Option<Array2<f64>> {
    let scale = unit_scale(gram);
    let gram = rescaled(gram, &scale);
    let rounding = gram.nrows() as f64 * f64::EPSILON;
    let lower = gram
        .cholesky(Side::Lower)
        .ok()
        .map(|factor| factor.lower_triangular())
        .filter(|lower| lower.diag().iter().all(|pivot| pivot * pivot > rounding));
    let mut root = match lower {
        Some(lower) => {
            let identity = Array2::<f64>::eye(gram.nrows());
            forward_substitution_lower_matrix(lower.view(), identity.view()).reversed_axes()
        }
        None => inverse_root(&gram)?,
    };
    root *= &scale.insert_axis(Axis(1));
    root.iter().all(|value| value.is_finite()).then_some(root)
}

/// Coefficients `K` of the directions of the enrichment that are new to the design, whitened
/// so that `Kᵀ·rest·K = I`. `whole` is the Gram matrix of the enrichment and `rest` that of
/// what the projection leaves.
///
/// A smooth kernel's directions fade geometrically without a gap, so how large the rest of
/// one is does not tell whether it is new (#2788, #2789). It is when the rest is above the
/// rounding of `rest` itself, and is more than rounding of the direction's own length.
fn new_directions(
    whole: &Array2<f64>,
    rest: &Array2<f64>,
    design_width: usize,
) -> Option<Array2<f64>> {
    let scale = unit_scale(whole);
    let whitening = inverse_root(&rescaled(rest, &scale))?;
    // The squared length of each direction for one unit of its rest.
    let whole = rescaled(whole, &scale);
    let (lengths, rotation) = eigen(&fast_atb(&whitening, &fast_ab(&whole, &whitening)))?;
    let rounding = design_width.max(scale.len()) as f64 * f64::EPSILON;
    let new: Vec<usize> =
        (0..lengths.len()).filter(|&index| lengths[index] * rounding < 1.0).collect();
    let mut directions = fast_ab(&whitening, &rotation.select(Axis(1), &new));
    directions *= &scale.insert_axis(Axis(1));
    (!new.is_empty()).then_some(directions)
}

/// The factors that give the columns behind a Gram matrix unit length, so that a rank does
/// not depend on their units: the rounding of a long column is not taken for a short one.
fn unit_scale(gram: &Array2<f64>) -> Array1<f64> {
    gram.diag().mapv(|square| if square > 0.0 { square.sqrt().recip() } else { 1.0 })
}

fn rescaled(gram: &Array2<f64>, scale: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn(gram.dim(), |(i, j)| gram[(i, j)] * (scale[i] * scale[j]))
}

/// `R` with `R·Rᵀ` the pseudo-inverse of the positive part of `matrix`, with a column for
/// every eigenvalue above the rounding of the largest.
fn inverse_root(matrix: &Array2<f64>) -> Option<Array2<f64>> {
    let (values, vectors) = eigen(matrix)?;
    let largest = values.iter().copied().fold(0.0, f64::max);
    scaled_vectors(&values, &vectors, largest * values.len() as f64 * f64::EPSILON)
}

/// The eigenvectors with a value above `floor`, each divided by the root of its value.
fn scaled_vectors(values: &Array1<f64>, vectors: &Array2<f64>, floor: f64) -> Option<Array2<f64>> {
    let kept: Vec<usize> = (0..values.len()).filter(|&index| values[index] > floor).collect();
    let mut root = vectors.select(Axis(1), &kept);
    for (mut column, &index) in root.columns_mut().into_iter().zip(&kept) {
        column /= values[index].sqrt();
    }
    (!kept.is_empty()).then_some(root)
}

fn eigen(matrix: &Array2<f64>) -> Option<(Array1<f64>, Array2<f64>)> {
    strict_symmetric_eigh(&symmetrize(matrix), SymmetricAssembly::Mirrored, Side::Lower).ok()
}

/// The rows `rows`, in increasing order, of a design in any storage. The design is read once
/// and in blocks, because a lazy one is computed as it is read.
pub fn gather_design_rows(design: &DesignMatrix, rows: &[usize]) -> Option<Array2<f64>> {
    const BLOCK: usize = 4096;
    let mut gathered = Array2::<f64>::zeros((rows.len(), design.ncols()));
    let mut taken = 0;
    for start in (0..design.nrows()).step_by(BLOCK) {
        let stop = (start + BLOCK).min(design.nrows());
        let count = rows[taken..].partition_point(|&row| row < stop);
        if count == 0 {
            continue;
        }
        let block = design.try_row_chunk(start..stop).ok()?;
        for (slot, &row) in rows[taken..taken + count].iter().enumerate() {
            gathered.row_mut(taken + slot).assign(&block.row(row - start));
        }
        taken += count;
    }
    (taken == rows.len() && gathered.iter().all(|value| value.is_finite())).then_some(gathered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::test_support::{assert_uniform, standard_normal};
    use faer::sparse::{SparseColMat, Triplet};
    use ndarray::{array, concatenate};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::f64::consts::PI;

    /// The two orders of summation behind the conditional law are one sum.
    #[test]
    fn the_leverage_sums_agree_over_columns_and_over_rows() {
        let (n, p, r) = (700, 9, 6);
        let mut rng = StdRng::seed_from_u64(4595);
        let mut draw = |columns| Array2::from_shape_fn((n, columns), |_| standard_normal(&mut rng));
        let (design, rows) = (draw(p), draw(r));
        let third = draw(1).column(0).to_owned();
        let (by_columns, squares) = couple_columns(&design, &rows, &third);
        let (by_rows, same_squares) = couple_rows(&design, &rows, &third);
        let size = by_columns.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
        let apart = (&by_columns - &by_rows).iter().fold(0.0_f64, |size, value| size.max(value.abs()));
        assert!(apart < 1e-10 * size, "{apart:e} apart at a size of {size:e}");
        assert!((squares - same_squares).abs() < 1e-10 * squares.abs().max(size), "{squares} and {same_squares}");
    }

    /// The middle of cell `row` of `n` on the unit interval.
    fn grid(row: usize, n: usize) -> f64 {
        (row as f64 + 0.5) / n as f64
    }

    fn columns(n: usize, functions: &[fn(f64) -> f64]) -> Array2<f64> {
        Array2::from_shape_fn((n, functions.len()), |(row, j)| functions[j](grid(row, n)))
    }

    fn noisy(n: usize, mean: fn(f64) -> f64, sd: f64, rng: &mut StdRng) -> Array1<f64> {
        (0..n).map(|row| mean(grid(row, n)) + sd * standard_normal(rng)).collect()
    }

    /// `β̂` of the regression of `y` on `design` with a ridge.
    fn ridge_fit(design: &Array2<f64>, y: &Array1<f64>, ridge: f64) -> Array1<f64> {
        let hessian = design.t().dot(design) + Array2::<f64>::eye(design.ncols()) * ridge;
        let factor = hessian.cholesky(Side::Lower).expect("a design of full rank");
        factor.solvevec(&design.t().dot(y))
    }

    fn residual_sum(design: &Array2<f64>, y: &Array1<f64>) -> f64 {
        let residual = y - &design.dot(&ridge_fit(design, y, 0.0));
        residual.dot(&residual)
    }

    /// A Gaussian model with unit weights at its ridge fit.
    fn gaussian(
        design: &Array2<f64>,
        y: &Array1<f64>,
        ridge: f64,
        dispersion: Option<f64>,
    ) -> Option<NullModel> {
        let ones = Array1::<f64>::ones(y.len());
        let score = y - &design.dot(&ridge_fit(design, y, ridge));
        NullModel::at_fit(DesignRows::Dense(design.clone()), ones.clone(), ones, score, dispersion)
    }

    /// With a design that holds the truth the p-values are uniform however hard the ridge
    /// shrinks the fit, for a known and for an estimated dispersion. With `RSS_λ/(n − edf)`
    /// as the scale the size at the 5% level was 1.1% here. A mean outside the design is
    /// detected.
    #[test]
    fn a_shrunken_gaussian_fit_has_uniform_p_values() {
        let n = 40;
        let design = columns(n, &[|_| 1.0, |x| x, |x| x * x, |x| x.powi(3)]);
        let finer = columns(n, &[|x| (6.0 * PI * x).sin(), |x| (6.0 * PI * x).cos(), |x| (9.0 * PI * x).sin()]);
        for dispersion in [Some(1.0), None] {
            let mut rng = StdRng::seed_from_u64(0x2774);
            let mut p_value = |mean: fn(f64) -> f64| {
                let y = noisy(n, mean, 1.0, &mut rng);
                let model = gaussian(&design, &y, 5.0, dispersion).expect("a residual");
                let result = model.test(finer.clone()).expect("three new directions");
                assert_eq!(result.rank, 3);
                result.p_value
            };
            let null = (0..2000)
                .map(|_| p_value(|x| 5.0 + 9.0 * x - 12.0 * x * x + 6.0 * x.powi(3)))
                .collect();
            assert_uniform(&format!("dispersion {dispersion:?}"), null);
            let missed = p_value(|x| 5.0 + 4.0 * (6.0 * PI * x).sin());
            assert!(missed < 1e-6, "p = {missed} with dispersion {dispersion:?}");
        }
    }

    /// At a heavily penalized fit the p-value is that of the classical `F` test of added
    /// variables, computed from two unpenalized regressions. The larger table has more rows than
    /// one block of [`add_product`].
    #[test]
    fn an_estimated_scale_gives_the_added_variable_f_test() {
        for n in [60, 1100] {
            let mut rng = StdRng::seed_from_u64(0xf);
            let design = columns(n, &[|_| 1.0, |x| x]);
            let finer = columns(n, &[|x| x * x, |x| x.powi(3), |x| (6.0 * x).sin()]);
            let y = noisy(n, |x| 0.5 + 2.0 * x + 0.4 * x * x, 0.3, &mut rng);
            let with = residual_sum(&concatenate![Axis(1), design, finer], &y);
            let left = n as f64 - 5.0;
            let f = (residual_sum(&design, &y) - with) / 3.0 / (with / left);

            let result = gaussian(&design, &y, 25.0, None).expect("a residual").test(finer);
            let result = result.expect("three new directions");
            assert!((result.statistic / (3.0 * f) - 1.0).abs() < 1e-8, "{result:?} against F = {f}");
            assert!((result.p_value / fisher_snedecor_sf(f, 3.0, left) - 1.0).abs() < 1e-8);
        }
    }

    /// Neither columns of the design in the enrichment nor the strength of the penalty move
    /// the statistic. A projection with the penalized Hessian has neither property.
    #[test]
    fn the_statistic_reads_only_what_the_design_cannot_represent() {
        let n = 300;
        let mut rng = StdRng::seed_from_u64(0x4242);
        let design = columns(n, &[|_| 1.0, |x| x, |x| (3.0 * x).cos()]);
        let finer = columns(n, &[|x| x * x, |x| (5.0 * x).sin()]);
        let y = noisy(n, |x| 1.0 + x + 0.8 * x * x, 0.4, &mut rng);
        let expected = gaussian(&design, &y, 0.0, Some(1.0)).expect("a model").test(finer.clone());
        let expected = expected.expect("two new directions");
        assert_eq!(expected.rank, 2);
        let shifted = &finer + &design.dot(&array![[7.0, -2.0], [0.5, 3.0], [-1.5, 4.0]]);
        // A column of the design whose length would hide the other two behind its rounding.
        let long = design.slice(s![.., 1..2]).mapv(|x| 1e4 * x);
        let padded = concatenate![Axis(1), long, finer];
        for ridge in [0.0, 1.0, 1e2, 1e4] {
            let model = gaussian(&design, &y, ridge, Some(1.0)).expect("a model");
            for enrichment in [&finer, &shifted, &padded] {
                let result = model.test(enrichment.clone()).expect("two new directions");
                assert_eq!(result.rank, 2);
                let change = result.statistic / expected.statistic - 1.0;
                assert!(change.abs() < 1e-8, "ridge {ridge}: moved by {change:e}");
            }
        }
        let inside = design.dot(&array![[2.0, -1.0], [0.5, 3.0], [1.0, 1.0]]);
        let model = gaussian(&design, &y, 1.0, Some(1.0)).expect("a model");
        assert_eq!(model.test(inside), Err(Refusal::NoTest));
    }

    /// The rank counts every mode of the enrichment that the design lacks, however short.
    /// Ranking them against the longest mode stopped at 12 of 18 (#2788, #2789).
    #[test]
    fn short_directions_count_as_new() {
        let n = 256;
        let mut rng = StdRng::seed_from_u64(0x2789);
        let mode = |row, j| (PI * grid(row, n) * j as f64).cos();
        let design = Array2::from_shape_fn((n, 6), |(row, j)| mode(row, j));
        let y = noisy(n, |_| 1.0, 0.1, &mut rng);
        let model = gaussian(&design, &y, 0.0, Some(0.01)).expect("a model");
        for (width, tail, mixed) in
            [(12, 0.55_f64, true), (18, 0.55, true), (24, 0.55, true), (14, 0.04, false)]
        {
            let mut enrichment = Array2::from_shape_fn((n, width), |(row, j)| {
                tail.powi(j as i32) * mode(row, j)
            });
            if mixed {
                // A reflection, after which every column holds every mode.
                let share = enrichment.sum_axis(Axis(1)) * (2.0 / width as f64);
                enrichment -= &share.insert_axis(Axis(1));
            }
            let result = model.test(enrichment).expect("new modes");
            assert_eq!(result.rank, width - 6, "{width} modes with lengths {tail}^j");
        }
    }

    /// With `W_H ≠ W_F` the residual is that of `e = W_F^(−½)s` regressed on `W_F^(−½)W_H X`.
    /// Without score variance a row has none, and a model that fits every row has none.
    #[test]
    fn the_unpenalized_residual_is_in_the_metric_of_the_score() {
        let n = 30;
        let mut rng = StdRng::seed_from_u64(11);
        let design = columns(n, &[|_| 1.0, |x| x, |x| x * x]);
        let curvature: Array1<f64> = (0..n).map(|row| 0.8 + grid(row, n).powi(2)).collect();
        let variance: Array1<f64> = (0..n).map(|row| 0.5 + grid(row, n)).collect();
        let root = variance.mapv(f64::sqrt);
        let e = noisy(n, |_| 0.0, 1.0, &mut rng);
        let score = &e * &root;
        let residual = |variance: &Array1<f64>| {
            let span = Span::of_dense(design.clone(), &curvature).expect("a design of full rank");
            unpenalized_residual(&span, &curvature, variance, &score)
        };
        let Some(Reference::Estimated { sum, df }) = residual(&variance) else {
            panic!("the residual exists");
        };
        let standardized = &design * &(&curvature / &root).insert_axis(Axis(1));
        assert!((sum / residual_sum(&standardized, &e) - 1.0).abs() < 1e-10);
        assert_eq!(df, 27.0);

        let mut silent = variance.clone();
        silent[4] = 0.0;
        assert!(residual(&silent).is_none());
        let y = array![0.1, 0.2, 0.4];
        assert!(gaussian(&columns(3, &[|_| 1.0, |x| x, |x| x * x]), &y, 1.0, None).is_none());
        let model = gaussian(&columns(3, &[|_| 1.0, |x| x]), &y, 1.0, None).expect("one row left");
        assert_eq!(model.test(columns(3, &[|x| x * x])), Err(Refusal::NoTest));
    }

    /// A slope and thirty curves of their own that represent it too, so that the Gram matrix is
    /// singular: stored densely, and by its few nonzeros.
    fn slope_and_curves(n: usize) -> (Array2<f64>, [DesignMatrix; 2]) {
        let curves = 30;
        let x = |row: usize| grid(row, n);
        let design = Array2::from_shape_fn((n, 1 + 3 * curves), |(row, column)| {
            match column.checked_sub(1) {
                None => x(row),
                Some(own) if own / 3 == row % curves => x(row).powi((own % 3) as i32),
                Some(_) => 0.0,
            }
        });
        let entries: Vec<_> = design
            .indexed_iter()
            .filter(|&(_, &value)| value != 0.0)
            .map(|((row, col), &val)| Triplet::new(row, col, val))
            .collect();
        let sparse = SparseColMat::try_new_from_triplets(n, design.ncols(), &entries)
            .expect("entries inside the matrix");
        (design.clone(), [DesignMatrix::from(design), DesignMatrix::from(sparse)])
    }

    /// A design with few nonzeros gives the same test as the same design stored densely, with equal
    /// weights, with different ones, and for a known scale.
    #[test]
    fn a_sparse_design_gives_the_test_of_the_dense_one() {
        let n = 1200;
        let mut rng = StdRng::seed_from_u64(0x4655);
        let x = |row: usize| grid(row, n);
        let (design, [stored, sparse]) = slope_and_curves(n);
        let rows: Vec<usize> = (0..n).collect();
        assert!(matches!(DesignRows::of(&stored, &rows), Some(DesignRows::Dense(_))));
        let finer = columns(n, &[|x| (4.0 * x).sin(), |x| (9.0 * x).cos(), |x| x]);
        let y = noisy(n, |x| 1.0 + x + 0.2 * (4.0 * x).sin(), 0.5, &mut rng);
        let score = &y - &design.dot(&ridge_fit(&design, &y, 3.0));
        let ones = Array1::<f64>::ones(n);
        let uneven = Array1::from_shape_fn(n, |row| if row == 7 { 0.0 } else { 0.8 + x(row).powi(2) });
        for (curvature, dispersion) in [(&ones, None), (&uneven, None), (&uneven, Some(0.25))] {
            let test = |design: &DesignMatrix| {
                let design = DesignRows::of(design, &rows).expect("finite rows");
                let sparse = matches!(design, DesignRows::Sparse(_));
                let model = NullModel::at_fit(design, curvature.clone(), ones.clone(), score.clone(), dispersion);
                (sparse, model.expect("a residual").test(finer.clone()).expect("new directions"))
            };
            let ((false, dense), (true, sparse)) = (test(&stored), test(&sparse)) else {
                panic!("each design keeps its storage");
            };
            assert_eq!((dense.rank, sparse.rank), (2, 2));
            let gap = sparse.statistic / dense.statistic - 1.0;
            assert!(gap.abs() < 1e-8, "{sparse:?} against {dense:?}");
        }
    }

    /// Sums over cells give the test of the same columns on the rows, whatever the storage and the
    /// weights: for cells of many rows with a factor each, and for rows that are cells of their own,
    /// where the smooth's own columns lie in the span of the finer ones.
    #[test]
    fn cells_give_the_test_of_their_rows() {
        let n = 1200;
        let mut rng = StdRng::seed_from_u64(0x4567);
        let (design, stored) = slope_and_curves(n);
        let rows: Vec<usize> = (0..n).collect();
        let mut shared = CellColumns {
            members: Vec::new(),
            ends: Vec::new(),
            values: Array2::from_shape_fn((60, 5), |_| standard_normal(&mut rng)),
            curves: vec![60],
        };
        for cell in 0..60 {
            // The last hundred rows are in no cell.
            let own = (0..n - 100).filter(|row| (row / 7) % 60 == cell);
            shared.members.extend(own.map(|row| (row, 0.5 + grid(row, n))));
            shared.ends.push(shared.members.len());
        }
        // The test on cells takes a constant out, which the design has not times this factor.
        let mass = shared.sums(1, |sum, _, factor| sum[0] += factor * factor);
        let mean = mass.t().dot(&shared.values) / mass.sum();
        shared.values -= &mean;
        let waves = columns(n, &[|x| (4.0 * x).sin(), |x| (9.0 * x).cos(), |x| 1.0 + x]);
        let backwards: Vec<usize> = (0..n).rev().collect();
        let single = CellColumns {
            members: backwards.iter().map(|&row| (row, 1.0)).collect(),
            ends: (1..=n).collect(),
            values: waves.select(Axis(0), &backwards),
            curves: vec![n],
        };
        assert_eq!(single.on_rows(n), waves);

        let y = noisy(n, |x| 1.0 + x + 0.2 * (4.0 * x).sin(), 0.5, &mut rng);
        let score = &y - &design.dot(&ridge_fit(&design, &y, 3.0));
        let ones = Array1::<f64>::ones(n);
        let uneven = Array1::from_shape_fn(n, |row| {
            if row == 7 { 0.0 } else { 0.8 + grid(row, n).powi(2) }
        });
        for (curvature, dispersion) in [(&ones, None), (&uneven, None), (&uneven, Some(0.25))] {
            for design in &stored {
                let design = DesignRows::of(design, &rows).expect("finite rows");
                let model = NullModel::at_fit(design, curvature.clone(), ones.clone(), score.clone(), dispersion);
                let model = model.expect("a residual");
                for (own, finer, rank) in [(0..0, &shared, 5), (1..91, &single, 2)] {
                    let by_rows = model.test(finer.on_rows(n)).expect("new directions");
                    let by_cells = model.test_on_cells(own, finer).expect("new directions");
                    assert_eq!((by_rows.rank, by_cells.rank), (rank, rank));
                    let gap = by_cells.statistic / by_rows.statistic - 1.0;
                    assert!(gap.abs() < 1e-8, "{by_cells:?} against {by_rows:?}");
                }
            }
        }
    }

    /// With finer columns on cells the p-values of a shrunken fit are uniform too, beside a second
    /// covariate that follows the first, and a missing wave is found.
    #[test]
    fn a_test_on_cells_has_uniform_p_values() {
        let (n, cells) = (384, 48);
        let mut rng = StdRng::seed_from_u64(0x2774_4567);
        let other: Array1<f64> =
            (0..n).map(|row| grid(row, n) + 0.3 * standard_normal(&mut rng)).collect();
        let design = Array2::from_shape_fn((n, 7), |(row, column)| match column {
            0..4 => grid(row, n).powi(column as i32),
            _ => other[row].powi(column as i32 - 3),
        });
        let finer = CellColumns {
            members: (0..n).map(|row| (row, 1.0)).collect(),
            ends: (1..=cells).map(|cell| cell * (n / cells)).collect(),
            values: Array2::from_shape_fn((cells, 12), |(cell, center)| {
                (grid(cell, cells) - grid(center, 12)).abs().powi(3)
            }),
            curves: vec![cells],
        };
        let mut p_value = |wave: f64| {
            let y: Array1<f64> = (0..n)
                .map(|row| {
                    let x = grid(row, n);
                    let mean = 5.0 + 9.0 * x - 12.0 * x * x + 2.0 * other[row];
                    mean + wave * (6.0 * PI * x).sin() + standard_normal(&mut rng)
                })
                .collect();
            let model = gaussian(&design, &y, 5.0, None).expect("a residual");
            model.test_on_cells(1..4, &finer).expect("new directions").p_value
        };
        assert_uniform("on cells", (0..2000).map(|_| p_value(0.0)).collect());
        let missed = p_value(0.8);
        assert!(missed < 1e-6, "p = {missed}");
    }

    /// The design cannot represent the steps of the finer columns. They are not counted as directions
    /// that it lacks, and the shortest mode beside them is: here `1e-6` as long as the longest, in
    /// columns that are mostly a constant.
    #[test]
    fn steps_between_cells_are_no_new_directions() {
        let (n, cells, own, width) = (4096, 256, 20, 40);
        let mut rng = StdRng::seed_from_u64(0x2789_4567);
        let mode = |place: f64, j: usize| (PI * place * j as f64).cos();
        let design = Array2::from_shape_fn((n, own + 1), |(row, j)| mode(grid(row, n), j));
        let y = noisy(n, |_| 1.0, 0.1, &mut rng);
        let mut finer = CellColumns {
            members: (0..n).map(|row| (row, 1.0)).collect(),
            ends: (1..=cells).map(|cell| cell * (n / cells)).collect(),
            values: Array2::from_shape_fn((cells, width), |(cell, j)| {
                0.7_f64.powi(j as i32) * mode(grid(cell, cells), j + 1)
            }),
            curves: vec![cells],
        };
        // A reflection, after which every column holds every mode.
        let share = finer.values.sum_axis(Axis(1)) * (2.0 / width as f64);
        finer.values -= &share.insert_axis(Axis(1));
        finer.values += 3.0;
        let model = gaussian(&design, &y, 0.0, Some(0.01)).expect("a model");
        let result = model.test_on_cells(1..own + 1, &finer).expect("new modes");
        assert_eq!(result.rank, width - own);
    }

    /// Units do not decide the rank of a design: a raw covariate of size 1e9 beside an
    /// intercept leaves both. An exact copy adds nothing.
    #[test]
    fn the_rank_of_a_design_does_not_depend_on_units() {
        let ones = Array1::<f64>::ones(50);
        let design = columns(50, &[|_| 1.0, |x| 1e9 * x, |x| x * x]);
        let (whitened, coordinates) = whiten(design.clone(), &ones).expect("three columns");
        let error = whitened.t().dot(&whitened) - Array2::<f64>::eye(3);
        assert!(error.iter().all(|value| value.abs() < 1e-10), "{error:?}");
        let back = whitened.dot(&coordinates) / &design - 1.0;
        assert!(back.iter().all(|value| value.abs() < 1e-10), "{back:?}");
        let copied = concatenate![Axis(1), design, design.slice(s![.., 1..])];
        assert_eq!(whiten(copied, &ones).expect("three directions").0.ncols(), 3);
    }

    #[test]
    fn gathering_reads_the_requested_rows() {
        let source = Array2::from_shape_fn((9000, 3), |(row, column)| (row * 3 + column) as f64);
        let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(source.clone()));
        let rows = [0, 4, 4095, 4096, 8999];
        let gathered = gather_design_rows(&design, &rows).expect("rows of the design");
        assert_eq!(gathered, source.select(Axis(0), &rows));
        assert_eq!(gather_design_rows(&design, &[0, 9000]), None);
    }

    /// A canonical model on a regular grid with six Chebyshev polynomials as the design and
    /// twelve cubic radial functions as the enrichment. The truth is in the design unless
    /// something is added to it.
    struct Canonical {
        design: Array2<f64>,
        enrichment: Array2<f64>,
        eta: Array1<f64>,
        family: CanonicalExponentialFamily,
    }

    impl Canonical {
        fn new(n: usize, family: CanonicalExponentialFamily) -> Self {
            let design = Array2::from_shape_fn((n, 6), |(row, degree)| {
                (degree as f64 * (2.0 * grid(row, n) - 1.0).acos()).cos()
            });
            let coefficients = match family {
                CanonicalExponentialFamily::BinomialLogit => array![0.3, 0.8, -0.5, 0.0, 0.0, 0.0],
                CanonicalExponentialFamily::PoissonLog => array![1.0, 0.5, -0.3, 0.0, 0.0, 0.0],
            };
            Self {
                eta: design.dot(&coefficients),
                enrichment: Array2::from_shape_fn((n, 12), |(row, column)| {
                    (grid(row, n) - grid(column, 12)).abs().powi(3)
                }),
                design,
                family,
            }
        }

        fn draw(&self, added: fn(f64) -> f64, rng: &mut StdRng) -> Array1<f64> {
            let n = self.eta.len();
            let one = |row: usize| {
                let mean = self.family.cumulants(self.eta[row] + added(grid(row, n))).mean;
                match self.family {
                    CanonicalExponentialFamily::BinomialLogit => {
                        f64::from(u8::from(rng.random::<f64>() < mean))
                    }
                    CanonicalExponentialFamily::PoissonLog => {
                        let (mut product, mut count) = (rng.random::<f64>(), 0.0);
                        while product > (-mean).exp() {
                            product *= rng.random::<f64>();
                            count += 1.0;
                        }
                        count
                    }
                }
            };
            (0..n).map(one).collect()
        }

        fn fit(&self, y: &Array1<f64>, start: Array1<f64>) -> Option<NullModel> {
            let ones = Array1::<f64>::ones(y.len());
            NullModel::canonical(self.design.clone(), y.view(), ones.view(), start, self.family)
        }
    }

    /// The conditional law holds both tails where `χ²_r` is off by the order `r/n`, and it
    /// rarely refuses. A truth that the design lacks is rejected.
    #[test]
    fn the_conditional_law_is_uniform_and_finds_a_missing_curve() {
        for family in [CanonicalExponentialFamily::BinomialLogit, CanonicalExponentialFamily::PoissonLog] {
            let mut rng = StdRng::seed_from_u64(0x20_26);
            let small = Canonical::new(200, family);
            let mut p_values = Vec::new();
            for _ in 0..4000 {
                let y = small.draw(|_| 0.0, &mut rng);
                let model = small.fit(&y, Array1::zeros(200)).expect("a null fit");
                match model.test(small.enrichment.clone()) {
                    Ok(result) => p_values.push(result.p_value),
                    Err(refusal) => assert_eq!(refusal, Refusal::OutsideExpansion),
                }
            }
            let refused = 4000 - p_values.len();
            assert!(refused < 40, "{family:?}: {refused} of 4000 refused");
            assert_uniform(&format!("{family:?}"), p_values);

            let large = Canonical::new(2000, family);
            let y = large.draw(|x| (20.0 * x).sin(), &mut rng);
            let model = large.fit(&y, Array1::zeros(2000)).expect("a null fit");
            let result = model.test(large.enrichment.clone()).expect("a test");
            assert!(result.p_value < 1e-8, "{family:?}: {result:?} without sin(20x)");
        }
    }

    /// The null fit solves the score equation from any start in the span of the design, and
    /// refuses a response its family cannot have.
    #[test]
    fn the_null_fit_solves_the_score_equation() {
        let binomial = Canonical::new(300, CanonicalExponentialFamily::BinomialLogit);
        let mut rng = StdRng::seed_from_u64(99);
        let mut y = binomial.draw(|_| 0.0, &mut rng);
        let start = binomial.design.column(1).mapv(|value| 3.0 * value);
        let model = binomial.fit(&y, start).expect("an interior fit");
        let gradient = binomial.design.t().dot(&model.score);
        assert!(gradient.iter().all(|value| value.abs() < 1e-4), "{gradient:?}");
        y[3] = -1.0;
        assert!(binomial.fit(&y, Array1::zeros(300)).is_none());
    }
}
