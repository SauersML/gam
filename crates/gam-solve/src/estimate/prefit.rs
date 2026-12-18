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

/// Show the rows of a design in order to `visit`. They are read a block at a time.
fn visit_rows(
    x: &DesignMatrix,
    check: &str,
    mut visit: impl FnMut(usize, ArrayView1<'_, f64>),
) -> Result<(), EstimationError> {
    let height = gam_runtime::resource::byte_balanced_row_chunk(x.ncols(), x.nrows());
    let mut buffer = Array2::zeros((height, x.ncols()));
    for start in (0..x.nrows()).step_by(height) {
        let end = (start + height).min(x.nrows());
        let mut block = buffer.slice_mut(s![..end - start, ..]);
        x.row_chunk_into(start..end, block.view_mut()).map_err(|err| {
            EstimationError::LayoutError(format!(
                "pre-fit {check} failed to stream design rows: {err}"
            ))
        })?;
        for (row, values) in (start..end).zip(block.rows()) {
            visit(row, values);
        }
    }
    Ok(())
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
        visit_rows(x_fit, "rank check", |row, values| {
            // A weight that is not a number goes into the Gram, which then decides nothing.
            if w[row] <= 0.0 {
                return;
            }
            for (a, &column_a) in column_indices.iter().enumerate() {
                for (b, &column_b) in column_indices[..=a].iter().enumerate() {
                    gram[[a, b]] += w[row] * values[column_a] * values[column_b];
                }
            }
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

/// What the messages of a design that cannot be read call this check.
const SEPARATION_CHECK: &str = "binomial separation check";

/// The columns of a direction that no response opposes, as places in `columns`, or `None` where
/// every direction is opposed.
///
/// Write `aᵢ` for a row's values in `columns`, turned round for the negative class. Along a `d`
/// with `aᵢ·d ≥ 0` on every row and `> 0` on some, the likelihood rises toward a supremum it never
/// attains: complete separation, or quasi-complete where some rows are tied at zero. Without such a
/// `d` it has a maximum (Albert & Anderson 1984).
///
/// Which of the two holds is decided and not searched for. Either such a `d` exists, or some
/// strictly positive combination of the rows is zero (Stiemke). Project `−Σᵢ aᵢ/‖aᵢ‖` onto the cone
/// of the rows, and let `d` be what is left over, with its sign changed. No row opposes `d`, since
/// a projection's remainder lies in the polar cone, and `‖d‖² = Σᵢ aᵢ·d/‖aᵢ‖`, since it is
/// orthogonal to the projection. So a `d` other than zero separates, and `d = 0` writes zero as
/// such a combination.
///
/// `rounding` bounds the error of each column's values and is empty where they are the design's
/// own. A row no longer than its rounding is zero and opposes nothing. `d` is known to the rounding
/// of the projection, of the sum and of the rows that both are made of.
fn separating_columns(
    class: &[Option<bool>],
    design: &DesignMatrix,
    columns: &[usize],
    rounding: &[f64],
) -> Result<Option<Vec<usize>>, EstimationError> {
    let norm = |values: &Array1<f64>| values.dot(values).sqrt();
    let turned = |row: usize, value: f64| if class[row] == Some(false) { -value } else { value };
    let row_rounding = rounding.iter().map(|value| value * value).sum::<f64>().sqrt();

    // The length of each row that has a class, and the sum of these rows at length one.
    let mut lengths = vec![0.0_f64; class.len()];
    let mut sums = vec![CompensatedSum::default(); columns.len()];
    let mut sizes = Array1::<f64>::zeros(columns.len());
    let mut inverse_lengths = 0.0_f64;
    visit_rows(design, SEPARATION_CHECK, |row, values| {
        if class[row].is_none() {
            return;
        }
        let square: f64 = columns.iter().map(|&column| values[column] * values[column]).sum();
        let length = square.sqrt();
        if length <= row_rounding {
            return;
        }
        lengths[row] = length;
        inverse_lengths += length.recip();
        for ((sum, size), &column) in sums.iter_mut().zip(&mut sizes).zip(columns) {
            let entry = turned(row, values[column]) / length;
            sum.add(entry);
            *size += entry.abs();
        }
    })?;
    // A design with a value that is not a number is refused where it is solved.
    if lengths.iter().any(|length| !length.is_finite()) {
        return Ok(None);
    }

    let opposite: Array1<f64> = sums.iter().map(|sum| -sum.value()).collect();
    let projection = crate::active_set::nonnegative_cone_projection_by_rows(
        &lengths,
        &opposite,
        |along| {
            let mut products = Array1::<f64>::zeros(class.len());
            visit_rows(design, SEPARATION_CHECK, |row, values| {
                if lengths[row] > 0.0 {
                    let terms = columns.iter().zip(along).map(|(&column, d)| values[column] * d);
                    products[row] = turned(row, terms.sum());
                }
            })
            .ok()?;
            Some(products)
        },
        |rows| {
            let mut gathered = design.try_row_gather(rows).ok()?.select(Axis(1), columns);
            for (mut values, &row) in gathered.rows_mut().into_iter().zip(rows) {
                values.mapv_inplace(|value| turned(row, value));
            }
            Some(gathered)
        },
    )
    .ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "double precision does not decide whether a combination of the {} columns that no \
             roughness penalty bounds separates the binary outcomes; rescale these columns, or ask \
             for the Jeffreys prior (firth), which fits either way",
            columns.len()
        ))
    })?;
    let multipliers: f64 = projection.multipliers.iter().map(|&(_, multiplier)| multiplier).sum();
    let band = projection.rounding
        + gam_linalg::roundoff::accumulation_growth(3) * norm(&sizes)
        + row_rounding * (inverse_lengths + multipliers);
    if norm(&projection.residual) <= band {
        return Ok(None);
    }
    // At least one entry is beyond its share of the band, because the whole is beyond all of it.
    let share = band / (columns.len() as f64).sqrt();
    let entries = projection.residual.iter().enumerate();
    Ok(Some(entries.filter(|(_, entry)| entry.abs() > share).map(|(place, _)| place).collect()))
}

/// The first of `columns` whose values alone keep the classes apart, as its place in `columns`, a
/// threshold between them and whether the positive class lies above it. The model has to be able to
/// put its threshold there: at zero, or anywhere if one of the columns is constant.
fn separating_threshold(
    class: &[Option<bool>],
    design: &DesignMatrix,
    columns: &[usize],
) -> Result<Option<(usize, f64, bool)>, EstimationError> {
    // The least and the greatest value of each column, in the negative and the positive class.
    let mut ranges = vec![[[f64::INFINITY, f64::NEG_INFINITY]; 2]; columns.len()];
    visit_rows(design, SEPARATION_CHECK, |row, values| {
        if let Some(is_positive) = class[row] {
            for (range, &column) in ranges.iter_mut().zip(columns) {
                let [least, greatest] = &mut range[usize::from(is_positive)];
                *least = least.min(values[column]);
                *greatest = greatest.max(values[column]);
            }
        }
    })?;
    let offset = ranges.iter().any(|[negative, positive]| {
        negative == positive && negative[0] == negative[1] && negative[0] != 0.0
    });
    Ok(ranges.iter().enumerate().find_map(|(place, [negative, positive])| {
        let above = positive[0] > negative[1];
        let (low, high) =
            if above { (negative[1], positive[0]) } else { (positive[1], negative[0]) };
        if low >= high {
            None
        } else if offset {
            Some((place, 0.5 * (low + high), above))
        } else {
            (low <= 0.0 && high >= 0.0).then_some((place, 0.0, above))
        }
    }))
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
    // The check reads every parametric scalar column whatever its ridge. A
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
    let Some(directions) = separating_columns(&class, design, &columns, rounding)? else {
        return Ok(());
    };
    let alone = separating_threshold(&class, design, &columns[..parametric.len()])?;
    if let Some((place, threshold, positive_above_threshold)) = alone {
        return Err(EstimationError::PrefitPerfectSeparationDetected {
            column_index: parametric[place],
            threshold,
            positive_above_threshold,
        });
    }
    let mut column_indices: Vec<usize> =
        directions.iter().flat_map(|&direction| sources[direction].iter().copied()).collect();
    column_indices.sort_unstable();
    column_indices.dedup();
    Err(EstimationError::PrefitLinearSeparationDetected { column_indices })
}

/// Directions inside one multi-column penalty block that no roughness penalty
/// bounds, as an orthonormal frame over the block's penalized columns.
#[derive(Clone, Debug)]
struct PenaltyFreeFrame {
    /// The realized design columns the frame's rows stand for.
    columns: Vec<usize>,
    /// `columns.len() × m`, orthonormal columns.
    frame: Array2<f64>,
    /// How far each of them may be from the direction it stands for.
    tilt: f64,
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
        let Some((free, tilt)) = super::rho_domain::psd_null_frame(&sum_except(None)) else {
            continue;
        };
        let mut ridge_frames = Vec::new();
        if normalized.len() > 1 {
            for (ridge, (_, rank)) in normalized.iter().enumerate() {
                let Some((companion_free, tilt)) =
                    super::rho_domain::psd_null_frame(&sum_except(Some(ridge)))
                else {
                    continue;
                };
                let ridge_only = companion_free.ncols() - free.ncols();
                let companion_rank = dim - companion_free.ncols();
                if ridge_only > 0 && ridge_only == *rank && *rank < companion_rank {
                    ridge_frames.push((companion_free, tilt));
                }
            }
        }
        if ridge_frames.is_empty() && free.ncols() > 0 {
            ridge_frames.push((free, tilt));
        }
        let columns: Vec<usize> = local.iter().map(|&column| range.start + column).collect();
        frames.extend(ridge_frames.into_iter().map(|(frame, tilt)| PenaltyFreeFrame {
            columns: columns.clone(),
            frame,
            tilt,
        }));
    }
    frames
}

/// `[X_direct, X_B1·F1, X_B2·F2, …]`: the design read along the directions the
/// check may use, the direct columns first; and per column, the largest
/// rounding band `γ_m Σ_j |x_ij f_j|` of any row's computed value and what the tilt of the
/// frame adds to it (zero for a direct column, which is copied).
///
/// A smooth that holds the constants repeats the intercept in one of these directions. Without the
/// tilt the difference of the two is a column of its own, at 1e-14 of their size, and it is the
/// curve that the penalty bounds least: a bump, which separates any bump in the responses.
fn project_onto_penalty_free_directions(
    x: &DesignMatrix,
    direct_columns: &[usize],
    frames: &[PenaltyFreeFrame],
) -> Result<(DesignMatrix, Vec<f64>), EstimationError> {
    let width =
        direct_columns.len() + frames.iter().map(|frame| frame.frame.ncols()).sum::<usize>();
    let mut projected = Array2::<f64>::zeros((x.nrows(), width));
    let mut rounding = vec![0.0_f64; width];
    visit_rows(x, SEPARATION_CHECK, |row, values| {
        let mut target = projected.row_mut(row);
        for (column, &global) in direct_columns.iter().enumerate() {
            target[column] = values[global];
        }
        let mut column = direct_columns.len();
        for frame in frames {
            let growth = gam_linalg::roundoff::accumulation_growth(frame.columns.len());
            let square: f64 = frame.columns.iter().map(|&global| values[global].powi(2)).sum();
            let tilted = frame.tilt * square.sqrt();
            for direction in frame.frame.columns() {
                let mut value = 0.0;
                let mut magnitude = 0.0_f64;
                for (&global, &weight) in frame.columns.iter().zip(direction) {
                    let term = values[global] * weight;
                    value += term;
                    magnitude += term.abs();
                }
                target[column] = value;
                rounding[column] = rounding[column].max(growth * magnitude + tilted);
                column += 1;
            }
        }
    })?;
    Ok((
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(projected)),
        rounding,
    ))
}
