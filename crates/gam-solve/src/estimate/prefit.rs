use super::*;

pub(crate) fn validate_penalty_specs(
    specs: &[PenaltySpec],
    p: usize,
    context: &str,
) -> Result<(), EstimationError> {
    for (idx, spec) in specs.iter().enumerate() {
        validate_penalty_spec_shape(idx, spec, p, context)?;
    }
    Ok(())
}

/// The rows of a design, a block of them at a time in one buffer.
struct DesignRows<'a> {
    x: &'a DesignMatrix,
    check: &'static str,
    buffer: Array2<f64>,
}

impl<'a> DesignRows<'a> {
    fn new(x: &'a DesignMatrix, check: &'static str) -> Self {
        let rows = gam_runtime::resource::byte_balanced_row_chunk(x.ncols(), x.nrows());
        Self { x, check, buffer: Array2::zeros((rows, x.ncols())) }
    }

    /// Show the rows in order to `visit` until it answers `false`. Whether it saw them all.
    fn visit(
        &mut self,
        mut visit: impl FnMut(usize, ArrayView1<'_, f64>) -> bool,
    ) -> Result<bool, EstimationError> {
        for start in (0..self.x.nrows()).step_by(self.buffer.nrows()) {
            let end = (start + self.buffer.nrows()).min(self.x.nrows());
            let mut block = self.buffer.slice_mut(s![..end - start, ..]);
            self.x.row_chunk_into(start..end, block.view_mut()).map_err(|err| {
                EstimationError::LayoutError(format!(
                    "pre-fit {} failed to stream design rows: {err}",
                    self.check
                ))
            })?;
            for (row, values) in (start..end).zip(block.rows()) {
                if !visit(row, values) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// The class of each row that carries weight. `None` where a response is neither 0 nor 1, or all
/// are the same.
fn binary_classes(y: ArrayView1<'_, f64>, w: ArrayView1<'_, f64>) -> Option<Vec<Option<bool>>> {
    let class = |(&y, &w): (&f64, &f64)| {
        if !w.is_finite() || w <= 0.0 {
            Some(None)
        } else if !y.is_finite() {
            None
        } else if y <= f64::EPSILON {
            Some(Some(false))
        } else if y >= 1.0 - f64::EPSILON {
            Some(Some(true))
        } else {
            None
        }
    };
    let classes: Vec<Option<bool>> = y.iter().zip(w).map(class).collect::<Option<_>>()?;
    let both = [false, true].iter().all(|&class| classes.contains(&Some(class)));
    both.then_some(classes)
}

/// The columns that no penalty touches.
pub(crate) fn unpenalized_columns<'a>(
    penalties: impl IntoIterator<Item = &'a CanonicalPenalty>,
    p: usize,
) -> Vec<usize> {
    let mut unpenalized = vec![true; p];
    for penalty in penalties {
        let diagonal = penalty.local.diag();
        let scale = diagonal.iter().fold(1.0_f64, |scale, value| scale.max(value.abs()));
        for (column, value) in penalty.col_range.clone().zip(diagonal) {
            if column < p && value.abs() > 1e-12 * scale {
                unpenalized[column] = false;
            }
        }
    }
    (0..p).filter(|&column| unpenalized[column]).collect()
}

/// Refuse a design whose unpenalized columns are linearly dependent. `xtwx` is the whole design's
/// `XᵀWX` where the fit already holds it; the rows are read only without it.
///
/// Where every eigenvalue clears the rounding, the Gram resolves every unpenalized direction, and
/// no condition number makes the model unfittable. The solve's error along the weakest direction
/// grows like `ε·cond`, but the standard error there is `σ/√λ_min` and equally large: such a
/// direction gets wide intervals, not a refusal. Whether the fit converges is certified by the
/// solver that runs it.
pub(crate) fn reject_prefit_unpenalized_rank_deficiency(
    w: ArrayView1<'_, f64>,
    x_fit: &DesignMatrix,
    xtwx: Option<&Array2<f64>>,
    penalties: &[CanonicalPenalty],
) -> Result<(), EstimationError> {
    let column_indices = unpenalized_columns(penalties, x_fit.ncols());
    let q = column_indices.len();
    if q <= 1 {
        return Ok(());
    }
    let gram = if let Some(xtwx) = xtwx {
        xtwx.select(Axis(0), &column_indices).select(Axis(1), &column_indices)
    } else {
        let mut gram = Array2::<f64>::zeros((q, q));
        DesignRows::new(x_fit, "rank check").visit(|row, values| {
            // A weight that is not a number goes into the Gram, which then decides nothing.
            if w[row] <= 0.0 {
                return true;
            }
            for (a, &column_a) in column_indices.iter().enumerate() {
                for (b, &column_b) in column_indices[..=a].iter().enumerate() {
                    gram[[a, b]] += w[row] * values[column_a] * values[column_b];
                }
            }
            true
        })?;
        for a in 0..q {
            for b in 0..a {
                gram[[b, a]] = gram[[a, b]];
            }
        }
        gram
    };
    let active_rows = crate::model_types::weighted_row_count(w);
    if active_rows == 0 || gram.iter().any(|value| !value.is_finite()) {
        return Ok(());
    }
    let (eigenvalues, _) = gram
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Ok(());
    }
    // An entry of the Gram sums one product per row, so its spectrum is off by at most
    // `rows·ε·λ_max`. A looser bound refused designs of full rank, such as two columns that differ
    // by 1e-6, with `λ_min ≈ 1e-12`.
    let largest = eigenvalues.iter().fold(0.0_f64, |scale, &value| scale.max(value.abs()));
    let tolerance = (active_rows.max(q) as f64) * f64::EPSILON * largest;
    let rank = eigenvalues.iter().filter(|&&value| value > tolerance).count();
    if rank == q {
        return Ok(());
    }
    Err(EstimationError::PrefitRankDeficientDesignDetected {
        rank,
        num_unpenalized_columns: q,
        min_eigenvalue: eigenvalues.iter().copied().fold(f64::INFINITY, f64::min),
        tolerance,
        column_indices,
    })
}

/// Refuse a fit with no more rows than unpenalized directions.
///
/// REML and LAML integrate the `M_p = p − rank(Σ_k S_k)` directions that no penalty touches out
/// under a flat prior, so the criterion is the density of the `n − M_p` contrasts orthogonal to
/// the unpenalized columns. With `n ≤ M_p` there are none: the unpenalized directions alone
/// reproduce the data, and no smoothing parameter has an optimum. With `n > M_p` the fit is
/// identified however large `p` is, because its penalty pins every other direction. (Whether the
/// data tell the unpenalized directions apart is the question of
/// [`reject_prefit_unpenalized_rank_deficiency`].)
///
/// An identified fit may still interpolate. Once the penalized directions that REML may release
/// span the contrasts, the marginal likelihood of a Gaussian has a finite limit as `φ → 0`, and on
/// some data its optimum lies there. That is the criterion's answer and not refused.
///
/// `n` counts the rows of positive weight, as the criterion does, and the rank is the balanced
/// structural rank of its `log|S|₊`, so both agree on `M_p`.
pub(crate) fn reject_prefit_unidentifiable_unpenalized_space(
    w: ArrayView1<'_, f64>,
    p: usize,
    penalties: &[CanonicalPenalty],
) -> Result<(), EstimationError> {
    let n_observations = crate::model_types::weighted_row_count(w);
    let penalty_rank = gam_terms::construction::balanced_penalty_structural_rank(
        penalties
            .iter()
            .map(|penalty| (penalty.local_ref().view(), penalty.col_range.clone())),
        p,
    )?;
    let unpenalized_dim = p.saturating_sub(penalty_rank);
    if n_observations > unpenalized_dim {
        return Ok(());
    }
    Err(EstimationError::PrefitUnpenalizedSpaceExceedsObservations {
        n_observations,
        unpenalized_dim,
        total_columns: p,
    })
}

/// The extremes of one column in each class.
struct ClassExtremes {
    negative: [f64; 2],
    positive: [f64; 2],
}

impl ClassExtremes {
    /// The threshold between the classes and whether the positive one lies above it, where their
    /// values do not overlap.
    fn separator(&self) -> Option<(f64, bool)> {
        let ([min_neg, max_neg], [min_pos, max_pos]) = (self.negative, self.positive);
        if min_pos > max_neg {
            Some((0.5 * (min_pos + max_neg), true))
        } else if min_neg > max_pos {
            Some((0.5 * (min_neg + max_pos), false))
        } else {
            None
        }
    }

    /// The threshold at which the classes meet without crossing it, where some row lies further
    /// past it than `band`.
    fn meeting_threshold(&self, band: f64) -> Option<f64> {
        let ([min_neg, max_neg], [min_pos, max_pos]) = (self.negative, self.positive);
        if max_neg <= min_pos && max_pos - min_neg > band {
            Some(0.5 * (max_neg + min_pos))
        } else if max_pos <= min_neg && max_neg - min_pos > band {
            Some(0.5 * (max_pos + min_neg))
        } else {
            None
        }
    }

    /// Whether every row has one value other than zero.
    fn is_constant(&self) -> bool {
        let value = self.positive[0];
        value != 0.0
            && value.is_finite()
            && [self.positive[1], self.negative[0], self.negative[1]].iter().all(|&v| v == value)
    }
}

/// The extremes of each of `columns` over the rows that have a class, or `None` when one of their
/// values is not finite.
fn class_extremes(
    class: &[Option<bool>],
    rows: &mut DesignRows<'_>,
    columns: &[usize],
) -> Result<Option<Vec<ClassExtremes>>, EstimationError> {
    let empty = [f64::INFINITY, f64::NEG_INFINITY];
    let mut extremes: Vec<ClassExtremes> =
        columns.iter().map(|_| ClassExtremes { negative: empty, positive: empty }).collect();
    let finite = rows.visit(|row, values| {
        let Some(is_positive) = class[row] else {
            return true;
        };
        for (extremes, &column) in extremes.iter_mut().zip(columns) {
            let value = values[column];
            if !value.is_finite() {
                return false;
            }
            let [low, high] =
                if is_positive { &mut extremes.positive } else { &mut extremes.negative };
            *low = low.min(value);
            *high = high.max(value);
        }
        true
    })?;
    Ok(finite.then_some(extremes))
}

/// The smallest signed margin of a direction in `columns` that has every row of the positive class
/// on one side of zero and every other on the other, from a perceptron's passes over the rows.
///
/// A margin is a rounded sum of products and counts only beyond the rounding of that sum (#2469).
fn linear_separator_margin(
    class: &[Option<bool>],
    rows: &mut DesignRows<'_>,
    columns: &[usize],
) -> Result<Option<f64>, EstimationError> {
    let growth = gam_linalg::roundoff::accumulation_growth(columns.len());
    // The signed margin of a row and the rounding of it.
    let margin = |direction: &[f64], values: ArrayView1<'_, f64>, sign: f64| {
        let (mut sum, mut magnitude) = (0.0, 0.0);
        for (&column, &coefficient) in columns.iter().zip(direction) {
            let term: f64 = coefficient * values[column];
            sum += term;
            magnitude += term.abs();
        }
        (sign * sum, growth * magnitude)
    };
    let sign = |is_positive: bool| if is_positive { 1.0 } else { -1.0 };

    let mut direction = vec![0.0_f64; columns.len()];
    for _ in 0..(8 * columns.len()).clamp(16, 128) {
        let mut mistakes = 0_usize;
        let finite = rows.visit(|row, values| {
            let Some(sign) = class[row].map(sign) else {
                return true;
            };
            let (signed_margin, rounding) = margin(&direction, values, sign);
            if signed_margin > rounding {
                return true;
            }
            mistakes += 1;
            let norm_sq: f64 = columns.iter().map(|&column| values[column] * values[column]).sum();
            if norm_sq > 0.0 && norm_sq.is_finite() {
                let step = sign / norm_sq;
                for (coefficient, &column) in direction.iter_mut().zip(columns) {
                    *coefficient += step * values[column];
                }
            }
            norm_sq.is_finite()
        })?;
        if !finite {
            return Ok(None);
        }
        if mistakes == 0 {
            break;
        }
    }

    let norm = direction.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Ok(None);
    }
    let mut smallest = f64::INFINITY;
    let separates = rows.visit(|row, values| {
        let Some(sign) = class[row].map(sign) else {
            return true;
        };
        let (signed_margin, rounding) = margin(&direction, values, sign);
        smallest = smallest.min(signed_margin / norm);
        rounding.is_finite() && signed_margin > rounding
    })?;
    Ok((separates && smallest.is_finite()).then_some(smallest))
}

/// Choose between the flat-prior and the Jeffreys-prior binomial estimator
/// before any solve (#3129).
///
/// A separated design has no finite maximum likelihood, and the certificates
/// of [`reject_prefit_binomial_separation`] decide that from the realized
/// design alone. On a Firth-capable binomial family a certificate arms the
/// Jeffreys prior `|I(β)|^½`, which bounds the coefficients along the
/// separating direction, and the returned evidence is the reason the fit
/// records for it. So the estimator is a function of the data and the design,
/// never of whether a flat-prior solve happened to certify.
///
/// The certificate stays a refusal only where the prior cannot be armed: an
/// optimized beta-logistic or mixture link appends link-parameter outer coordinates
/// that the Firth outer derivative does not define (#2654).
pub(crate) fn arm_jeffreys_on_prefit_binomial_separation(
    cfg: &mut RemlConfig,
    opts: &ExternalOptimOptions,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x_fit: &DesignMatrix,
    penalties: &[CanonicalPenalty],
) -> Result<Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>, EstimationError> {
    let Err(refusal) = reject_prefit_binomial_separation(cfg, y, w, x_fit, penalties) else {
        return Ok(None);
    };
    let Some(evidence) = refusal.separation_arming_evidence() else {
        return Err(refusal);
    };
    if !opts.family.supports_firth() || opts.fit.optimize_beta_logistic || opts.fit.optimize_mixture {
        return Err(refusal);
    }
    cfg.firth_bias_reduction = true;
    Ok(Some(evidence))
}

pub(crate) fn reject_prefit_binomial_separation(
    cfg: &RemlConfig,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    x_fit: &DesignMatrix,
    penalties: &[CanonicalPenalty],
) -> Result<(), EstimationError> {
    let read = matches!(cfg.likelihood.spec.response, ResponseFamily::Binomial)
        && !cfg.firth_bias_reduction
        && matches!(
            cfg.likelihood.spec.link,
            InverseLink::Standard(
                StandardLink::Logit | StandardLink::Probit | StandardLink::CLogLog
            ) | InverseLink::LatentCLogLog(_)
                | InverseLink::BetaLogistic(_)
                | InverseLink::Mixture(_)
        );
    let Some(class) = read.then(|| binary_classes(y, w)).flatten() else {
        return Ok(());
    };
    // The certificate reads every parametric scalar column whatever its ridge. A
    // one-column penalty block is a parametric effect's null-recovery ridge
    // (b7b874a2a): along a separating direction REML sends its λ toward zero, so it
    // bounds nothing there. Multi-column blocks are basis expansions, and enough
    // basis columns separate any response, so their columns stay out (#2898);
    // only the directions inside them that no roughness penalty bounds are read
    // (`penalty_free_block_frames`).
    let parametric = unpenalized_columns(
        penalties.iter().filter(|penalty| penalty.col_range.len() > 1),
        x_fit.ncols(),
    );
    let frames = penalty_free_block_frames(penalties, x_fit.ncols());
    // The columns read, parametric ones first, and those of the design each is made from.
    let sources: Vec<&[usize]> = parametric
        .iter()
        .map(std::slice::from_ref)
        .chain(frames.iter().flat_map(|frame| {
            std::iter::repeat_n(frame.columns.as_slice(), frame.frame.ncols())
        }))
        .collect();
    if sources.is_empty() {
        return Ok(());
    }
    let projection = if frames.is_empty() {
        None
    } else {
        Some(project_onto_penalty_free_directions(x_fit, &parametric, &frames)?)
    };
    let (design, columns, rounding): (&DesignMatrix, Vec<usize>, &[f64]) = match &projection {
        None => (x_fit, parametric.clone(), &[]),
        Some((projected, rounding)) => (projected, (0..sources.len()).collect(), rounding),
    };
    let mut rows = DesignRows::new(design, "binomial separation check");
    let Some(extremes) = class_extremes(&class, &mut rows, &columns)? else {
        return Ok(());
    };
    for (&column_index, extremes) in parametric.iter().zip(&extremes) {
        if let Some((threshold, positive_above_threshold)) = extremes.separator() {
            return Err(EstimationError::PrefitPerfectSeparationDetected {
                column_index,
                threshold,
                positive_above_threshold,
            });
        }
    }
    let (min_signed_margin, directions): (f64, Vec<usize>) =
        if let Some(margin) = linear_separator_margin(&class, &mut rows, &columns)? {
            (margin, (0..sources.len()).collect())
        } else if let Some(directions) = quasi_separator(&extremes, parametric.len(), rounding) {
            (0.0, directions)
        } else {
            return Ok(());
        };
    let mut column_indices: Vec<usize> =
        directions.iter().flat_map(|&direction| sources[direction].iter().copied()).collect();
    column_indices.sort_unstable();
    column_indices.dedup();
    Err(EstimationError::PrefitLinearSeparationDetected {
        min_signed_margin,
        num_unpenalized_columns: directions.len(),
        column_indices,
    })
}

/// A quasi-complete separator along one penalty-free direction `k` of a smooth, as `k` and the
/// column that makes its offset, if it needs one.
///
/// The classes' values of the column `z_k` meet at a threshold `t` without crossing it, and some
/// row lies strictly past it. Then `±(z_k − t)` is ≥ 0 on every row and > 0 on some, so the
/// likelihood rises without bound along that direction toward a supremum it never attains, and the
/// flat prior leaves the posterior improper there (Albert & Anderson 1984). The offset must be
/// expressible: `t = 0`, or some column has one nonzero value on every row (the intercept).
///
/// Rows tied at the threshold have margin exactly zero, which no rounding band can certify, so the
/// comparisons read the values as computed: identical design rows give identical values, and a row
/// whose value the arithmetic cannot tell from `t` is tied to it. The row past the threshold must
/// clear both rows' rounding.
///
/// Only the directions of smooths, from `first` on, are read. The null-space ridge keeps each inner
/// problem bounded while REML drives its λ to the rail, so a flat-prior fit returns a railed
/// optimum instead of refusing, and nothing downstream would engage the Jeffreys prior.
fn quasi_separator(
    extremes: &[ClassExtremes],
    first: usize,
    rounding: &[f64],
) -> Option<Vec<usize>> {
    let constant = extremes.iter().position(ClassExtremes::is_constant);
    (first..extremes.len()).find_map(|k| {
        let threshold = extremes[k].meeting_threshold(2.0 * rounding[k])?;
        if threshold == 0.0 {
            return Some(vec![k]);
        }
        constant.map(|offset| vec![k, offset])
    })
}

/// Directions inside one multi-column penalty block that no roughness penalty
/// bounds, as an orthonormal frame over the block's penalized columns.
#[derive(Clone, Debug)]
struct PenaltyFreeFrame {
    /// The realized design columns the frame's rows stand for.
    columns: Vec<usize>,
    /// `columns.len() × m`, orthonormal columns.
    frame: Array2<f64>,
}

/// The directions of each multi-column penalty block that are either free of
/// every penalty on the block or bounded only by a null-space ridge.
///
/// A null-space ridge is the one-column ridge's argument on a basis: it is the
/// penalty on a block whose range is exactly the null space its companions
/// leave, so along those directions it is the only bound, and along a
/// separating one REML sends its λ toward zero. A double penalty ships the
/// ridge beside its roughness penalty, and that pair is symmetric in every
/// algebraic invariant (each one's range is the other's null space); the
/// ridge is the smaller member, the low-order kernel of the roughness penalty
/// it completes, and a pair of equal ranks names neither. A tensor product's
/// margin penalty never qualifies: its companions leave free only part of
/// its range. Blocks whose column ranges overlap another block's are read as
/// before, not at all.
fn penalty_free_block_frames(penalties: &[CanonicalPenalty], p: usize) -> Vec<PenaltyFreeFrame> {
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for penalty in penalties {
        let range = &penalty.col_range;
        if range.len() > 1 && range.end <= p && !ranges.contains(range) {
            ranges.push(range.clone());
        }
    }
    let overlaps = |left: &std::ops::Range<usize>, right: &std::ops::Range<usize>| {
        left.start < right.end && right.start < left.end
    };

    let mut frames = Vec::new();
    for range in &ranges {
        if ranges
            .iter()
            .any(|other| other != range && overlaps(other, range))
        {
            continue;
        }
        let members: Vec<&CanonicalPenalty> = penalties
            .iter()
            .filter(|penalty| {
                penalty.col_range == *range && penalty.local.dim() == (range.len(), range.len())
            })
            .collect();
        // A column no penalty on the block touches is already read on its own.
        let unpenalized = unpenalized_columns(members.iter().copied(), p);
        let local: Vec<usize> = (0..range.len())
            .filter(|&column| unpenalized.binary_search(&(range.start + column)).is_err())
            .collect();
        let dim = local.len();
        if dim == 0 {
            continue;
        }
        // Each penalty at unit spectral scale, so none hides under another's rounding band.
        let normalized: Vec<(Array2<f64>, usize)> = members
            .iter()
            .filter_map(|penalty| {
                let scale = penalty
                    .positive_eigenvalues
                    .iter()
                    .fold(0.0_f64, |acc, &value| acc.max(value));
                (scale.is_finite() && scale > 0.0).then(|| {
                    let block = penalty
                        .local
                        .select(Axis(0), &local)
                        .select(Axis(1), &local);
                    (block / scale, penalty.positive_eigenvalues.len())
                })
            })
            .collect();
        let sum_except = |skip: Option<usize>| {
            let mut sum = Array2::<f64>::zeros((dim, dim));
            for (index, (matrix, _)) in normalized.iter().enumerate() {
                if Some(index) != skip {
                    sum += matrix;
                }
            }
            sum
        };
        let Some(free) = super::rho_domain::psd_null_frame(&sum_except(None)) else {
            continue;
        };
        let mut ridge_frames = Vec::new();
        if normalized.len() > 1 {
            for (ridge, (_, rank)) in normalized.iter().enumerate() {
                let Some(companion_free) = super::rho_domain::psd_null_frame(&sum_except(Some(ridge)))
                else {
                    continue;
                };
                let ridge_only = companion_free.ncols() - free.ncols();
                let companion_rank = dim - companion_free.ncols();
                if ridge_only > 0 && ridge_only == *rank && *rank < companion_rank {
                    ridge_frames.push(companion_free);
                }
            }
        }
        if ridge_frames.is_empty() && free.ncols() > 0 {
            ridge_frames.push(free);
        }
        let columns: Vec<usize> = local.iter().map(|&column| range.start + column).collect();
        frames.extend(ridge_frames.into_iter().map(|frame| PenaltyFreeFrame {
            columns: columns.clone(),
            frame,
        }));
    }
    frames
}

/// `[X_direct, X_B1·F1, X_B2·F2, …]`: the design read along the directions the
/// certificate may use, the direct columns first; and per column, the largest
/// rounding band `γ_m Σ_j |x_ij f_j|` of any row's computed value (zero for a
/// direct column, which is copied).
fn project_onto_penalty_free_directions(
    x: &DesignMatrix,
    direct_columns: &[usize],
    frames: &[PenaltyFreeFrame],
) -> Result<(DesignMatrix, Vec<f64>), EstimationError> {
    let width =
        direct_columns.len() + frames.iter().map(|frame| frame.frame.ncols()).sum::<usize>();
    let mut projected = Array2::<f64>::zeros((x.nrows(), width));
    let mut rounding = vec![0.0_f64; width];
    DesignRows::new(x, "binomial separation check").visit(|row, values| {
        let mut target = projected.row_mut(row);
        for (column, &global) in direct_columns.iter().enumerate() {
            target[column] = values[global];
        }
        let mut column = direct_columns.len();
        for frame in frames {
            let growth = gam_linalg::roundoff::accumulation_growth(frame.columns.len());
            for direction in frame.frame.columns() {
                let mut value = 0.0;
                let mut magnitude = 0.0_f64;
                for (&global, &weight) in frame.columns.iter().zip(direction) {
                    let term = values[global] * weight;
                    value += term;
                    magnitude += term.abs();
                }
                target[column] = value;
                rounding[column] = rounding[column].max(growth * magnitude);
                column += 1;
            }
        }
        true
    })?;
    Ok((
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(projected)),
        rounding,
    ))
}
