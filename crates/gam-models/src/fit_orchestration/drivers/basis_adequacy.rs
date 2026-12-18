// The basis check of every smooth of a fitted standard model (#2774): is there structure left
// in its covariates that its basis cannot represent?
//
// `include!`d into `drivers/mod.rs`. The test itself is `gam_terms::inference::basis_adequacy`;
// here is what it is given: the finer basis of a term, the rows, and the fitted model on them.

use gam_terms::inference::basis_adequacy::{
    BasisAdequacyResult, CanonicalExponentialFamily, CellColumns, DesignRows, NullModel, Refusal,
    gather_design_rows,
};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// Why a term's adequacy check produced (or failed to produce) a verdict.
///
/// This is a REASON, not a status code: every non-`Tested` value names the
/// specific piece of evidence that was absent, so a reader of an undetermined
/// row never has to guess whether the check passed, failed, or never ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BasisAdequacyProvenance {
    /// The lack-of-fit test ran against a radial enrichment of the term's own
    /// covariates. `p_value` is meaningful.
    RadialEnrichment,
    /// The term has no continuous structural covariates to enrich over — a
    /// pure random effect, a factor-level block, or a `by=` gate with no
    /// smooth axis.
    NoContinuousCovariates,
    /// Every structural covariate of the term is constant on the training rows,
    /// so no enrichment of it can carry information.
    DegenerateCovariates,
    /// The alternative, of at most 256 functions and one for eight rows, would be no WIDER
    /// than the term's own basis. Testing a lower-resolution alternative than the fit already
    /// uses would answer a different question, so nothing is reported.
    EnrichmentBudgetBelowRealizedWidth,
    /// The enrichment basis could not be built (degenerate center geometry,
    /// an ill-conditioned kernel chart).
    EnrichmentBuildFailed,
    /// The fit did not retain the IRLS row state (weights, working response,
    /// linear predictor) the score needs.
    NoIrlsRowState,
    /// No direction of the enrichment is new to the design, the design is zero or not finite
    /// on the rows of the test, or it leaves no residual to estimate the scale from.
    StatisticUnavailable,
    /// The dispersion of a fit whose family fixes it is not a finite positive number.
    DispersionUnavailable,
    /// Canonical binomial/Poisson fits only: the unpenalized null-model MLE the
    /// conditional reference is built at did not certify on the test's rows
    /// (a rank-deficient unpenalized design, or a line search that stalled in
    /// roundoff before the Newton decrement reached the objective's rounding
    /// band).
    NullFitUnavailable,
    /// Canonical binomial/Poisson fits only: the expansion of the score's
    /// conditional law left its range of validity — its covariance was not
    /// positive definite or its variance correction drove the reference scale
    /// non-positive. That happens where high-leverage rows sit at an extreme
    /// fitted mean; a number there would be an uncalibrated one.
    ConditionalReferenceUnavailable,
}

impl BasisAdequacyProvenance {
    /// Serialized label carried into the model payload and the Python surface.
    pub fn label(self) -> &'static str {
        match self {
            Self::RadialEnrichment => "radial_enrichment",
            Self::NoContinuousCovariates => "no_continuous_covariates",
            Self::DegenerateCovariates => "degenerate_covariates",
            Self::EnrichmentBudgetBelowRealizedWidth => "enrichment_budget_below_realized_width",
            Self::EnrichmentBuildFailed => "enrichment_build_failed",
            Self::NoIrlsRowState => "no_irls_row_state",
            Self::StatisticUnavailable => "statistic_unavailable",
            Self::DispersionUnavailable => "dispersion_unavailable",
            Self::NullFitUnavailable => "null_fit_unavailable",
            Self::ConditionalReferenceUnavailable => "conditional_reference_unavailable",
        }
    }
}

/// One smooth term's basis-adequacy row.
///
/// `p_value` is `None` exactly when `provenance != RadialEnrichment`; the two
/// are emitted together so an absent verdict never appears without its reason.
/// The fit measures the row and the model carries it, because the score needs the
/// converged IRLS row state, which is not saved.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BasisAdequacyRow {
    pub name: String,
    pub term_idx: usize,
    /// Realized coefficient width of the term — the `k'` a caller compares EDF
    /// against.
    pub basis_dim: usize,
    /// Dimension of the term's joint penalty null space. Those columns are
    /// never shrunk, so `basis_dim − nullspace_dim` is the penalizable capacity
    /// and the part of `k'` that EDF saturation is actually about.
    pub nullspace_dim: usize,
    /// The term's effective degrees of freedom — the influence-matrix trace over
    /// its coefficient block, the same number `summary().smooth_terms` reports.
    ///
    /// Carried HERE, beside `basis_dim` and `nullspace_dim`, because the three
    /// only mean anything together. The natural reading of a summary table is
    /// `edf` against `basis_dim`, and on a 16-D radial smooth that reads 20.9 of
    /// 24 — 87%, "saturated" — while the PENALIZED part is 3.9 of a capacity of
    /// 7. The null space is `d + 1` columns that are unpenalized and therefore
    /// always fully used; comparing against `basis_dim` counts them as evidence
    /// of saturation when they are evidence of nothing (#2774).
    ///
    /// `None` when the term owns no penalty block whose EDF could be traced.
    pub edf: Option<f64>,
    /// Realized column width of the higher-resolution alternative the residuals
    /// were tested against (equal to its center count — the spec-chart builder's
    /// width is a function of the centers alone, so the reference d.f. of the
    /// test cannot depend on which rows the basis was evaluated at).
    pub enrichment_dim: Option<usize>,
    /// Estimable enrichment directions left after the design was projected out
    /// — the reference d.f. of the test, and a direct measure of how much NEW
    /// resolution the alternative carried.
    pub enrichment_rank: Option<usize>,
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub provenance: BasisAdequacyProvenance,
}

impl BasisAdequacyRow {
    /// Whether this row is evidence that the term's basis is too small at the
    /// given family-wise level.
    ///
    /// `None` — never `false` — when no test ran: "not measured" and "measured
    /// and adequate" are different states and a caller must be able to tell
    /// them apart.
    pub(crate) fn is_inadequate_at(&self, level: f64) -> Option<bool> {
        self.p_value.map(|p| p < level)
    }
}

/// Resolution multiple the enrichment aims for, relative to the term's realized
/// width. The alternative has to be a genuinely finer representation of the same
/// covariates; 4× is the smallest multiple that showed usable power on the #2774
/// fixture (a 2× enrichment of a 24-column 16-D Duchon reads p ≈ 2e-3 where 4×
/// reads p ≈ 1e-8), and larger multiples buy little because the reference d.f.
/// grows with them.
const ENRICHMENT_WIDTH_MULTIPLE: usize = 4;

/// Floor on the enrichment width. Below ~32 directions the χ² reference is
/// coarse enough that moderate lack of fit hides inside it.
const ENRICHMENT_WIDTH_MIN: usize = 32;

/// Ceiling on the enrichment width, independent of `n`. Past a few hundred
/// directions the reference d.f. grows faster than the non-centrality for any
/// realistic alternative, so a wider enrichment is strictly worse AND more
/// expensive.
const ENRICHMENT_WIDTH_MAX: usize = 256;

/// Rows per center: never ask for a kernel chart the data cannot condition.
const ENRICHMENT_ROWS_PER_CENTER: usize = 8;

/// Cells along each covariate for one center. The finest functions between the centers lose about a
/// tenth of their square to the steps from cell to cell, and the others less.
const CELLS_PER_CENTER_AND_AXIS: usize = 3;

/// Bytes for the terms that are tested side by side.
const TESTS_BYTE_BUDGET: f64 = 2.56e8;

/// The enrichment width a term asks for before the row count limits it —
/// an upper bound on the width [`enrichment_width`] returns at any `n`.
fn enrichment_target(realized_width: usize) -> usize {
    realized_width
        .saturating_mul(ENRICHMENT_WIDTH_MULTIPLE)
        .clamp(ENRICHMENT_WIDTH_MIN, ENRICHMENT_WIDTH_MAX)
}

/// Flop budget, in multiply-adds per term, for the conditional reference of a
/// canonical binomial/Poisson fit. Its third-order terms cost
/// `O(m·(q·p²/2 + q²·p))` — the `H ∘ H` coupling of the enrichment's rows
/// through the design's leverage, or `O(m²·(p + 2q))` over pairs of rows where
/// that is less — where the Gaussian reference takes `O(m·p)`.
const CONDITIONAL_REFERENCE_FLOP_BUDGET: f64 = 2.0e10;

/// Row cap under which the conditional reference fits its flop budget for a
/// `design_width`-column design and an enrichment no wider than
/// `enrichment_width`. Exact on any fixed row subset, like the Gaussian test,
/// so the cap costs power and nothing else.
fn conditional_reference_row_cap(design_width: usize, enrichment_width: usize) -> usize {
    let p = design_width.max(1) as f64;
    let q = enrichment_width.max(1) as f64;
    let per_row = q * p * p / 2.0 + q * q * p;
    (CONDITIONAL_REFERENCE_FLOP_BUDGET / per_row).floor() as usize
}

/// The enrichment width for a term whose curves are fitted on `fitted_rows`, or `None` when that
/// cannot beat the realized width.
fn enrichment_width(realized_width: usize, fitted_rows: usize) -> Option<usize> {
    let width = enrichment_target(realized_width).min(fitted_rows / ENRICHMENT_ROWS_PER_CENTER);
    (width > realized_width).then_some(width)
}

/// How many cells the finer columns with `centers` centers over `dimension` covariates get, out of
/// `rows` rows: a power of two, or one for each row.
fn cell_count(centers: usize, dimension: usize, rows: usize) -> usize {
    let each = CELLS_PER_CENTER_AND_AXIS.saturating_pow(dimension as u32);
    let wanted = each.saturating_mul(centers).clamp(1, rows.max(1));
    wanted.next_power_of_two().min(rows)
}

/// The rows of `covariates` in `cells` parts of nearly equal size, a number from [`cell_count`].
/// Each part is halved again at its median along the axis on which it is longest.
fn equal_mass_cells(covariates: ArrayView2<'_, f64>, cells: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..covariates.nrows()).collect();
    let mut parts: Vec<&mut [usize]> = vec![order.as_mut_slice()];
    for _ in 0..cells.next_power_of_two().ilog2() {
        parts = gam_runtime::parallel::fan_out(|| {
            parts.into_par_iter().flat_map_iter(|part| halves(part, covariates)).collect()
        });
    }
    parts.into_iter().map(|part| part.to_vec()).collect()
}

fn halves<'a>(part: &'a mut [usize], covariates: ArrayView2<'_, f64>) -> Vec<&'a mut [usize]> {
    let middle = part.len() / 2;
    if middle == 0 {
        return vec![part];
    }
    let length = |axis: usize| {
        let ends = part.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &row| {
            let value = covariates[[row, axis]];
            (value.min(low), value.max(high))
        });
        ends.1 - ends.0
    };
    let axes = (0..covariates.ncols()).map(|axis| (length(axis), axis));
    let first = (f64::NEG_INFINITY, 0);
    let axis = axes.fold(first, |longest, next| if next.0 > longest.0 { next } else { longest }).1;
    part.select_nth_unstable_by(middle, |&a, &b| {
        covariates[[a, axis]].total_cmp(&covariates[[b, axis]]).then(a.cmp(&b))
    });
    let (low, high) = part.split_at_mut(middle);
    vec![low, high]
}

/// Cap on the number of rows the report is computed on.
///
/// The test is exact on any fixed subset of the rows, so the cap costs power only, of which
/// there is plenty: on the fixture of #2774 with 200,000 rows the p-value went from 3e-258 to
/// 1.4e-53, and the time of fit and check from 27% above the time without the check to 0.3%.
const REPORT_ROW_CAP: usize = 50_000;

/// Byte budget for the design on the rows of the test. A wide model lowers the row count
/// and is still checked.
const GATHERED_DESIGN_BYTE_BUDGET: f64 = 2.56e8;

/// Multiplier of the golden-ratio odd constant used to walk the LCG state for
/// the within-stratum offsets. Any odd multiplier gives full period on
/// `u64`; this one is the standard 64-bit Weyl increment.
const ROW_SELECTION_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

/// The rows the report is computed on. `reference_cap` is the row count the reference law's own
/// cost admits.
fn report_rows(n_rows: usize, design_width: usize, reference_cap: usize) -> Vec<usize> {
    let byte_cap = (GATHERED_DESIGN_BYTE_BUDGET / (8.0 * design_width.max(1) as f64)) as usize;
    evenly_drawn_rows(n_rows, REPORT_ROW_CAP.min(byte_cap).min(reference_cap).max(1))
}

/// Strictly increasing rows, at most `cap` of them: one from each of equally wide strata, so that
/// rows sorted by time or by subject are covered evenly. The draw has a fixed seed, and the same
/// fit always gets the same rows.
pub(crate) fn evenly_drawn_rows(n_rows: usize, cap: usize) -> Vec<usize> {
    if n_rows <= cap {
        return (0..n_rows).collect();
    }
    let mut state: u64 = 0x2774_2774_2774_2774;
    let mut rows = Vec::with_capacity(cap);
    for stratum in 0..cap {
        let lo = (stratum as u128 * n_rows as u128 / cap as u128) as usize;
        let hi = ((stratum as u128 + 1) * n_rows as u128 / cap as u128) as usize;
        let width = hi.saturating_sub(lo).max(1);
        state = state.wrapping_add(ROW_SELECTION_STRIDE);
        let mixed = state ^ (state >> 31);
        rows.push((lo + (mixed % width as u64) as usize).min(n_rows - 1));
    }
    rows.dedup();
    rows
}

/// Gather a full-length row vector down to the selected rows.
fn select_rows(values: ArrayView1<'_, f64>, rows: &[usize]) -> Array1<f64> {
    Array1::from_iter(rows.iter().map(|&row| values[row]))
}

/// Standardized copy of the term's structural covariate columns.
///
/// Per-axis standardization is what makes ONE isotropic radial enrichment a
/// sensible alternative for every smooth kind: it removes the units and the
/// relative scales of the covariates, which the fitted term already handles its
/// own way (an input scale, per-axis anisotropy, a tensor product's marginals).
/// Constant columns carry no information and are dropped rather than producing a
/// zero-variance kernel axis.
fn standardized_covariates(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    rows: &[usize],
) -> Option<Array2<f64>> {
    let n = rows.len();
    if n == 0 {
        return None;
    }
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for &col in feature_cols {
        if col >= data.ncols() {
            return None;
        }
        let column = data.column(col);
        let mut values = Array1::<f64>::zeros(n);
        for (local, &row) in rows.iter().enumerate() {
            let value = *column.get(row)?;
            if !value.is_finite() {
                return None;
            }
            values[local] = value;
        }
        // Standardized on the SELECTED rows, so the enrichment's geometry is a
        // property of the sample the test is computed on rather than of rows it
        // never sees.
        let mean = values.sum() / n as f64;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (n.max(2) - 1) as f64;
        let sd = variance.sqrt();
        if !(sd.is_finite() && sd > 0.0) {
            continue;
        }
        values
            .iter_mut()
            .for_each(|value| *value = (*value - mean) / sd);
        kept.push(values);
    }
    if kept.is_empty() {
        return None;
    }
    let mut out = Array2::<f64>::zeros((n, kept.len()));
    for (index, column) in kept.iter().enumerate() {
        out.column_mut(index).assign(column);
    }
    Some(out)
}

/// The reference high-resolution alternative for a smooth over `covariates`.
///
/// A Duchon kernel at `centers` equal-mass centers, at the same
/// `(nullspace_order, power)` the formula front end resolves by default for that
/// dimension. Deliberately NOT the term's own basis kind rebuilt at a larger
/// `k`: the question a basis-adequacy check should answer is "is there ANY
/// smooth structure in these covariates the fit cannot represent", and a smooth
/// whose *kind* is wrong for the data (an isotropic Matérn with a badly-learned
/// range, say) would be invisible to an enrichment drawn from that same wrong
/// kind. Building one canonical alternative also means every term type — 1-D
/// spline, tensor product, radial, manifold — is tested by the same object with
/// the same null, instead of by a per-kind rebuild whose calibration would have
/// to be established separately for each.
///
/// The basis depends on its centers alone: a data-metric chart would make the
/// enrichment's dimension depend on the rows it is evaluated at, and the
/// reference d.f. of a test may not depend on that.
///
/// With no more centers than the constant and the linear functions there is no such spline.
/// The smooths under test have those functions already.
fn radial_enrichment(covariates: ArrayView2<'_, f64>, centers: usize) -> Option<Array2<f64>> {
    let dimension = covariates.ncols();
    if dimension == 0 || centers < dimension + 2 {
        return None;
    }
    let strategy = CenterStrategy::EqualMass {
        num_centers: centers,
    };
    let design = gam_terms::basis::select_centers_by_strategy(covariates, &strategy)
        .and_then(|centers| {
            let open = vec![None; dimension];
            gam_terms::basis::FixedDuchonBasis::new(centers.view(), 2, &open, None, None)?
                .design(covariates)
        })
        .ok()?;
    design.iter().all(|value| value.is_finite()).then_some(design)
}

/// The rows each curve of a term is fitted on, as positions in `rows`, with the factor
/// that multiplies the curve there.
///
/// A plain smooth is one curve over every row. A `by=` variable multiplies the curve by
/// its value or by its level's indicator, and a factor smooth has a curve for every level.
fn fitted_curves(
    basis: &SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
    rows: &[usize],
) -> Option<Vec<Vec<(usize, f64)>>> {
    let column = |col: usize| (col < data.ncols()).then(|| select_rows(data.column(col), rows));
    match basis {
        SmoothBasisSpec::ByVariable { inner, by_col, by } => {
            let factor = column(*by_col)?.mapv_into(|value| by.factor(value));
            let mut curves = fitted_curves(inner, data, rows)?;
            for curve in &mut curves {
                curve.iter_mut().for_each(|(row, weight)| *weight *= factor[*row]);
                curve.retain(|&(_, weight)| weight != 0.0);
            }
            Some(curves)
        }
        SmoothBasisSpec::FactorSmooth { spec } => {
            let mut levels = std::collections::BTreeMap::<u64, Vec<(usize, f64)>>::new();
            for (row, &value) in column(spec.group_col)?.iter().enumerate() {
                let level = gam_data::canonical_level_bits(value);
                levels.entry(level).or_default().push((row, 1.0));
            }
            Some(levels.into_values().collect())
        }
        _ => Some(vec![(0..rows.len()).map(|row| (row, 1.0)).collect()]),
    }
}

/// The alternative a term is tested against: for each of its curves a finer radial basis
/// over the covariates of that curve's rows, multiplied as the curve is.
///
/// An alternative over the covariates alone would blame the misfit of one level on every
/// level, miss misfits that cancel between levels, and hardly see what `f(x)·z` lacks where
/// `z` varies around zero.
fn term_enrichment(
    basis: &SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
    rows: &[usize],
    realized_width: usize,
    by_rows: bool,
) -> Result<CellColumns, BasisAdequacyProvenance> {
    let features = basis.structural_feature_cols();
    if features.is_empty() {
        return Err(BasisAdequacyProvenance::NoContinuousCovariates);
    }
    let curves = fitted_curves(basis, data, rows)
        .ok_or(BasisAdequacyProvenance::DegenerateCovariates)?;
    let fitted_rows: usize = curves.iter().map(Vec::len).sum();
    // This is the width of the whole alternative, so the curves share it.
    let width = enrichment_width(realized_width, fitted_rows)
        .ok_or(BasisAdequacyProvenance::EnrichmentBudgetBelowRealizedWidth)?;
    finer_columns(data, &features, rows, &curves, width, by_rows)
}

/// Radial bases over the covariates `features` for each of `curves`, with `width` centers
/// together. They are evaluated at the middle of each of the [`cell_count`] cells of a curve's
/// rows, or `by_rows`.
fn finer_columns(
    data: ArrayView2<'_, f64>,
    features: &[usize],
    rows: &[usize],
    curves: &[Vec<(usize, f64)>],
    width: usize,
    by_rows: bool,
) -> Result<CellColumns, BasisAdequacyProvenance> {
    let mut missing = BasisAdequacyProvenance::DegenerateCovariates;
    let (mut members, mut ends, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
    let mut ends_of_curves = Vec::new();
    for curve in curves {
        let own: Vec<usize> = curve.iter().map(|&(row, _)| rows[row]).collect();
        let Some(covariates) = standardized_covariates(data, features, &own) else {
            continue;
        };
        missing = BasisAdequacyProvenance::EnrichmentBuildFailed;
        let (rows, dimension) = covariates.dim();
        let centers = (width / curves.len()).min(rows / ENRICHMENT_ROWS_PER_CENTER);
        let count = if by_rows { rows } else { cell_count(centers, dimension, rows) };
        let cells = equal_mass_cells(covariates.view(), count);
        let mut middles = Array2::<f64>::zeros((cells.len(), dimension));
        for (mut middle, cell) in middles.rows_mut().into_iter().zip(&cells) {
            for &row in cell {
                middle += &covariates.row(row);
            }
            middle /= cell.len() as f64;
        }
        if let Some(radial) = radial_enrichment(middles.view(), centers) {
            for cell in &cells {
                members.extend(cell.iter().map(|&row| curve[row]));
                ends.push(members.len());
            }
            ends_of_curves.push(ends.len());
            blocks.push(radial);
        }
    }
    if blocks.is_empty() {
        return Err(missing);
    }
    let columns: usize = blocks.iter().map(|radial| radial.ncols()).sum();
    let mut values = Array2::<f64>::zeros((ends.len(), columns));
    let (mut row, mut column) = (0, 0);
    for radial in &blocks {
        let (rows, columns) = radial.dim();
        values.slice_mut(s![row..row + rows, column..column + columns]).assign(radial);
        (row, column) = (row + rows, column + columns);
    }
    Ok(CellColumns { members, ends, values, curves: ends_of_curves })
}

/// The response side of a standard fit, for the conditional law of a canonical family.
pub struct BasisAdequacyResponse<'a> {
    /// The response on the fit's rows (a proportion for binomial).
    pub y: ArrayView1<'a, f64>,
    /// Prior weights on the fit's rows (the trial count for binomial).
    pub prior_weights: ArrayView1<'a, f64>,
    /// From [`basis_adequacy_canonical_family`]; `None` is the Gaussian law.
    pub canonical_family: Option<CanonicalExponentialFamily>,
}

/// The canonical exponential family a standard fit's likelihood is, when its
/// row law is exactly that family's: binomial-logit and Poisson-log with no
/// link wiggle (which makes the linear predictor a non-linear function of
/// estimated parameters, and `Xᵀ(w∘y)` is then no longer sufficient).
pub fn basis_adequacy_canonical_family(
    likelihood: &LikelihoodSpec,
    has_link_wiggle: bool,
) -> Option<CanonicalExponentialFamily> {
    if has_link_wiggle {
        return None;
    }
    match (&likelihood.response, &likelihood.link) {
        (ResponseFamily::Binomial, InverseLink::Standard(gam_problem::StandardLink::Logit)) => {
            Some(CanonicalExponentialFamily::BinomialLogit)
        }
        (ResponseFamily::Poisson, InverseLink::Standard(gam_problem::StandardLink::Log)) => {
            Some(CanonicalExponentialFamily::PoissonLog)
        }
        _ => None,
    }
}

/// One finite value on each of `rows`, from a vector over all `n` rows of the fit.
fn on_report_rows(
    values: ArrayView1<'_, f64>,
    n: usize,
    rows: &[usize],
) -> Result<Array1<f64>, BasisAdequacyProvenance> {
    (values.len() == n && values.iter().all(|value| value.is_finite()))
        .then(|| select_rows(values, rows))
        .ok_or(BasisAdequacyProvenance::NoIrlsRowState)
}

/// The fitted model of a canonical family on `rows` at its unpenalized maximum likelihood,
/// whose score is referred to its conditional law.
fn canonical_model(
    design: &DesignMatrix,
    fit: &UnifiedFitResult,
    response: &BasisAdequacyResponse<'_>,
    family: CanonicalExponentialFamily,
    rows: &[usize],
) -> Result<NullModel, BasisAdequacyProvenance> {
    let state = fit.artifacts.pirls.as_ref().ok_or(BasisAdequacyProvenance::NoIrlsRowState)?;
    let on_rows =
        |values: ArrayView1<'_, f64>| on_report_rows(values, design.nrows(), rows);
    let eta = on_rows(state.final_eta.view())?;
    let y = on_rows(response.y)?;
    let prior_weights = on_rows(response.prior_weights)?;
    let gathered = gather_design_rows(design, rows)
        .ok_or(BasisAdequacyProvenance::StatisticUnavailable)?;
    NullModel::canonical(gathered, y.view(), prior_weights.view(), eta, family)
        .ok_or(BasisAdequacyProvenance::NullFitUnavailable)
}

/// The fitted model on `rows` at the penalized fit, for a score that is Gaussian or nearly so.
/// `gathered` holds those rows of its design, which has `n` rows in all.
fn model_at_fit(
    gathered: DesignRows,
    n: usize,
    fit: &UnifiedFitResult,
    rows: &[usize],
) -> Result<NullModel, BasisAdequacyProvenance> {
    let state = fit.artifacts.pirls.as_ref().ok_or(BasisAdequacyProvenance::NoIrlsRowState)?;
    let on_rows = |values: ArrayView1<'_, f64>| on_report_rows(values, n, rows);
    let dispersion = if fit.likelihood_scale.wald_scale_is_estimated() {
        None
    } else {
        let known = fit.coefficient_covariance_scale().unwrap_or(f64::NAN);
        if !(known.is_finite() && known > 0.0) {
            return Err(BasisAdequacyProvenance::DispersionUnavailable);
        }
        Some(known)
    };
    let curvature = on_rows(state.finalweights.view())?;
    let variance = on_rows(state.solveweights.view())?;
    // The likelihood's score. The working response of a Firth fit also carries the prior's.
    let score = on_rows(state.likelihood_score().view())?;
    NullModel::at_fit(gathered, curvature, variance, score, dispersion)
        .ok_or(BasisAdequacyProvenance::StatisticUnavailable)
}

/// The lack-of-fit p-value of one refinement of a smooth: do the residuals of `fit` on
/// `design` follow the columns that `finer`, the smooth's design at a larger size, adds to it?
/// With `given`, the design of another size, only what `finer` adds to both counts. `None` where
/// the rows leave no test.
///
/// The report asks for any structure at all, with an alternative of at most
/// [`ENRICHMENT_WIDTH_MAX`] directions, so it has no answer for a wider smooth. This asks about
/// the refinement at hand and has one at every size.
pub(crate) fn refinement_lack_of_fit(
    design: &DesignMatrix,
    given: Option<&DesignMatrix>,
    finer: &DesignMatrix,
    fit: &UnifiedFitResult,
) -> Option<f64> {
    let width = design.ncols() + given.map_or(0, |given| given.ncols()) + finer.ncols();
    let rows = refinement_rows(design.nrows(), width);
    let finer = gather_design_rows(finer, &rows)?;
    let mut fitted = gather_design_rows(design, &rows)?;
    if let Some(given) = given {
        let given = gather_design_rows(given, &rows)?;
        fitted = ndarray::concatenate(Axis(1), &[fitted.view(), given.view()]).ok()?;
    }
    let model = model_at_fit(DesignRows::Dense(fitted), design.nrows(), fit, &rows).ok()?;
    let tested = model.test(finer).ok()?;
    Some(tested.p_value)
}

/// The rows for a test with `width` columns in all. Their cap keeps the products near
/// [`CONDITIONAL_REFERENCE_FLOP_BUDGET`] and leaves three rows for the scale per column tested.
fn refinement_rows(n_rows: usize, width: usize) -> Vec<usize> {
    let affordable = CONDITIONAL_REFERENCE_FLOP_BUDGET / (width as f64).powi(2);
    report_rows(n_rows, width, (affordable as usize).max(4 * width))
}

/// The least lack-of-fit p-value of `fit` on `design` against radial bases with each of these
/// numbers of `centers` over the covariates of its smooth `basis` with the columns `own`. `None`
/// where the rows leave no test.
///
/// The larger sizes of that smooth themselves would answer the same question, but their penalties
/// take longer than the test: for 688 centers seconds, on any number of rows.
pub(crate) fn finer_centers_lack_of_fit(
    (basis, own): (&SmoothBasisSpec, Range<usize>),
    data: ArrayView2<'_, f64>,
    design: &DesignMatrix,
    centers: &[usize],
    fit: &UnifiedFitResult,
) -> Option<f64> {
    let width = design.ncols() + centers.iter().max()?;
    let rows = refinement_rows(design.nrows(), width);
    let model = model_at_fit(DesignRows::of(design, &rows)?, design.nrows(), fit, &rows).ok()?;
    let features = basis.structural_feature_cols();
    let curves = fitted_curves(basis, data, &rows)?;
    let tested = centers.iter().filter_map(|&centers| {
        let finer = finer_columns(data, &features, &rows, &curves, centers, false).ok()?;
        Some(model.test_on_cells(own.clone(), &finer).ok()?.p_value)
    });
    tested.reduce(f64::min)
}

/// The basis check of every smooth of a fitted standard model.
///
/// It runs with every fit and never fails: a term without a test gets a row with the reason.
/// `data` is the numeric matrix the design was built from, whose columns
/// `SmoothBasisSpec::structural_feature_cols` counts.
pub fn basis_adequacy_report(
    data: ArrayView2<'_, f64>,
    design: &gam_terms::smooth::TermCollectionDesign,
    spec: &gam_terms::smooth::TermCollectionSpec,
    fit: &UnifiedFitResult,
    response: &BasisAdequacyResponse<'_>,
) -> Vec<BasisAdequacyRow> {
    let terms = &design.smooth.terms;
    let n_rows = design.design.nrows();
    if terms.is_empty() || terms.len() != spec.smooth_terms.len() || data.nrows() != n_rows {
        return Vec::new();
    }
    let widths: Vec<usize> = terms.iter().map(|term| term.coeff_range.len()).collect();
    let widest = widths.iter().map(|&width| enrichment_target(width)).max();
    let widest = widest.unwrap_or(ENRICHMENT_WIDTH_MIN);
    let columns = design.column_layout().smooth_ranges;
    let per_term_edf = |idx: usize| -> Option<f64> {
        let penalties = design.smooth_term_penalty_range(idx).ok().flatten()?;
        let edf = fit.per_term_edf(columns[idx].1.clone(), penalties.start, penalties.len());
        edf.is_finite().then_some(edf)
    };
    // The conditional law costs more the wider the design is, so it has a row budget of its
    // own, at the widest enrichment any term can ask for.
    let reference_cap = match response.canonical_family {
        Some(_) => conditional_reference_row_cap(design.design.ncols(), widest),
        None => usize::MAX,
    };
    let rows = report_rows(n_rows, design.design.ncols(), reference_cap);
    // Read once for all terms: a lazy design is computed as it is read.
    let model = match response.canonical_family {
        Some(family) => canonical_model(&design.design, fit, response, family, &rows),
        None => DesignRows::of(&design.design, &rows)
            .ok_or(BasisAdequacyProvenance::StatisticUnavailable)
            .and_then(|gathered| model_at_fit(gathered, n_rows, fit, &rows)),
    };
    // The conditional law reads the finer columns row by row.
    let by_rows = response.canonical_family.is_some();
    let test = |idx: usize| -> Result<(usize, BasisAdequacyResult), BasisAdequacyProvenance> {
        let model = model.as_ref().map_err(|reason| *reason)?;
        let basis = &spec.smooth_terms[idx].basis;
        let finer = term_enrichment(basis, data, &rows, widths[idx], by_rows)?;
        let tested = model.test_on_cells(columns[idx].1.clone(), &finer);
        let result = tested.map_err(|refusal| match refusal {
            Refusal::NoTest => BasisAdequacyProvenance::StatisticUnavailable,
            Refusal::OutsideExpansion => BasisAdequacyProvenance::ConditionalReferenceUnavailable,
        })?;
        Ok((finer.values.ncols(), result))
    };
    // Side by side, as many as have their finer columns and the sums of the design over their cells
    // in the memory for all.
    let cells = |term: &gam_terms::smooth::SmoothTermSpec| {
        cell_count(widest, term.basis.structural_feature_cols().len(), rows.len())
    };
    let cells = if by_rows { None } else { spec.smooth_terms.iter().map(cells).max() };
    let bytes = 8.0 * cells.unwrap_or(rows.len()) as f64 * (design.design.ncols() + widest) as f64;
    let together = ((TESTS_BYTE_BUDGET / bytes) as usize).clamp(1, terms.len());
    (0..terms.len())
        .step_by(together)
        .flat_map(|first| {
            let group = first..(first + together).min(terms.len());
            gam_runtime::parallel::fan_out(|| {
                group.into_par_iter().map(|idx| (idx, test(idx))).collect::<Vec<_>>()
            })
        })
        .map(|(idx, tested)| {
            let (measured, provenance) = match tested {
                Ok(measured) => (Some(measured), BasisAdequacyProvenance::RadialEnrichment),
                Err(reason) => (None, reason),
            };
            BasisAdequacyRow {
                name: terms[idx].name.clone(),
                term_idx: idx,
                basis_dim: widths[idx],
                nullspace_dim: terms[idx].wald_unpenalized_dim(),
                edf: per_term_edf(idx),
                enrichment_dim: measured.as_ref().map(|(columns, _)| *columns),
                enrichment_rank: measured.as_ref().map(|(_, result)| result.rank),
                statistic: measured.as_ref().map(|(_, result)| result.statistic),
                p_value: measured.map(|(_, result)| result.p_value),
                provenance,
            }
        })
        .collect()
}

/// Family-wise level at which a fit-time note is raised.
///
/// A per-term 0.1% Bonferroni-corrected over the model's smooth terms. The
/// threshold is stringent on purpose: this note fires on the ordinary fit path
/// for every model, so its false-alarm rate is a property of the whole engine's
/// output, not of one report a user asked for. Measured on the #2774 fixture at
/// the small (`n = 3000`) tier, a correctly specified 16-D Duchon fit clears
/// `p < 0.001` in 0 of 20 replicates while the underfitted one trips it in 18 of
/// 20 — so the corrected level keeps the note essentially silent on adequate
/// fits without giving up the detection it exists for. Callers wanting the
/// ordinary 5% read `p_value` themselves.
pub const BASIS_ADEQUACY_NOTE_LEVEL: f64 = 1.0e-3;

/// The rows whose lack-of-fit test rejects basis adequacy at the family-wise
/// [`BASIS_ADEQUACY_NOTE_LEVEL`], Bonferroni-corrected over the tested terms.
///
/// This is the advisory reading only. The adaptive resolution loop does not
/// act on a significance level: it screens with the statistic's own
/// deviance-per-parameter reading and lets the refit's REML evidence decide.
pub(crate) fn basis_adequacy_rows_lacking_fit(
    rows: &[BasisAdequacyRow],
) -> impl Iterator<Item = &BasisAdequacyRow> {
    let tested = rows
        .iter()
        .filter(|row| row.p_value.is_some())
        .count()
        .max(1);
    let level = BASIS_ADEQUACY_NOTE_LEVEL / tested as f64;
    rows.iter()
        .filter(move |row| row.is_inadequate_at(level).unwrap_or(false))
}

/// The user-facing advisories a basis-adequacy report produces, in the same
/// `inference_notes` channel as the mgcv-style basis-reduction notes.
///
/// Only `Inadequate` terms produce a note. An `Undetermined` row is not an
/// advisory — it is an absence of evidence, and saying so at fit time on every
/// random-effect term would drown the channel it shares.
pub(crate) fn basis_adequacy_notes(rows: &[BasisAdequacyRow]) -> Vec<String> {
    basis_adequacy_rows_lacking_fit(rows)
        .map(|row| {
            let p_value = row.p_value.unwrap_or(f64::NAN);
            let rank = row.enrichment_rank.unwrap_or(0);
            // The penalized reading, stated rather than left to be derived: a
            // reader who compares total EDF against the column count sees a
            // 16-D radial smooth as 87% saturated at 65% of its real capacity,
            // because `nullspace_dim` of those columns are unpenalized and are
            // always fully used.
            let capacity = row.basis_dim.saturating_sub(row.nullspace_dim);
            let occupancy = match row.edf {
                Some(edf) if capacity > 0 => format!(
                    ", using {:.2} of its {capacity} penalizable dimensions",
                    (edf - row.nullspace_dim as f64).clamp(0.0, capacity as f64)
                ),
                _ => String::new(),
            };
            format!(
                "basis adequacy: smooth '{}' is too coarse. The residuals still have a pattern \
                 in its variables that it cannot follow (lack-of-fit p = {p_value:.3e} against \
                 {rank} finer directions). Refit with a larger basis (a larger k) for this term and \
                 compare. The convergence certificate covers the optimizer only, not the basis. The \
                 term has {} coefficient columns, {} of them unpenalized{occupancy}.",
                row.name, row.basis_dim, row.nullspace_dim,
            )
        })
        .collect()
}
