//! The design of a whole term collection, with each smooth identified against the rest.

use super::*;

use super::shape_constraints::shape_constraint_rows;
use super::structure_analysis::smooth_has_frozen_identifiability;
use crate::basis::{
    BSplineBoundaryConditions, ConstantCurvatureIdentifiability, FixedRowSpaceProjector,
    MaternIdentifiability, SphericalSplineIdentifiability, coefficients_orthogonal_to,
    positive_spectral_frame_from_gram,
};
use ndarray::ArrayView1;

/// `n⁻¹ bᵀb` for the column `b` of a linear term. A ridge with it charges `n⁻¹‖bβ‖²`, which belongs
/// to the fitted effect and not to the units of `b`.
pub(super) fn linear_function_mass(
    column: ArrayView1<'_, f64>,
    term_name: &str,
) -> Result<f64, BasisError> {
    if column.is_empty() {
        crate::bail_invalid_basis!(
            "linear term '{term_name}' cannot define a function-space penalty on zero rows"
        );
    }
    let scale = column.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    if !scale.is_finite() {
        crate::bail_invalid_basis!(
            "linear term '{term_name}' has a non-finite realized design column"
        );
    }
    if scale == 0.0 {
        crate::bail_invalid_basis!(
            "linear term '{term_name}' is identically zero and cannot carry a recoverable effect"
        );
    }
    let scaled_mean_square = column
        .iter()
        .map(|&value| {
            let normalized = value / scale;
            normalized * normalized
        })
        .sum::<f64>()
        / column.len() as f64;
    let mass = scale * scale * scaled_mean_square;
    if !mass.is_finite() || mass <= 0.0 {
        crate::bail_invalid_basis!(
            "linear term '{term_name}' has an invalid empirical function mass {mass}"
        );
    }
    Ok(mass)
}

/// Build a collection whose spatial centers have already been planned.
pub fn build_planned_term_collection_design(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
) -> Result<TermCollectionDesign, BasisError> {
    build_planned_term_collection(data, spec, SmoothPenaltyDemand::Realize)
}

fn build_planned_term_collection(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    demand: SmoothPenaltyDemand,
) -> Result<TermCollectionDesign, BasisError> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

    let n = data.nrows();
    let p_intercept = usize::from(term_collection_has_global_intercept(spec));
    let p_lin = spec.linear_terms.len();

    let (locals, (random_blocks_result, linear_block_result)) = rayon::join(
        || {
            spec.smooth_terms
                .par_iter()
                .map(|term| -> Result<_, BasisError> {
                    build_single_local_smooth_term_for(data, term, demand)
                })
                .collect::<Result<Vec<_>, _>>()
        },
        || {
            rayon::join(
                || {
                    spec.random_effect_terms
                        .par_iter()
                        .map(|term| build_random_effect_block(data, term))
                        .collect::<Result<Vec<_>, _>>()
                },
                || -> Result<Option<Array2<f64>>, BasisError> {
                    if p_lin == 0 {
                        return Ok(None);
                    }

                    let mut out = Array2::<f64>::zeros((n, p_lin));
                    for (j, linear) in spec.linear_terms.iter().enumerate() {
                        out.column_mut(j).assign(&linear.realized_design_column(data)?);
                    }
                    Ok(Some(out))
                },
            )
        },
    );

    let locals = locals?;
    let random_blocks = random_blocks_result?;
    let linear_block = linear_block_result?;
    // A frozen spec keeps the mass of its training rows: a covariate that varies over those
    // can be constant on the rows of a prediction (#1561).
    let linear_function_masses = match linear_block.as_ref() {
        Some(block) => spec
            .linear_terms
            .iter()
            .enumerate()
            .map(|(j, term)| -> Result<Option<f64>, BasisError> {
                if !term.double_penalty {
                    return Ok(None);
                }
                if let Some(frozen_mass) = term.frozen_function_mass {
                    return Ok(Some(frozen_mass));
                }
                linear_function_mass(block.column(j), &term.name).map(Some)
            })
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };

    let (smooth, affine_offset) =
        place_smooth_terms(data, &spec.linear_terms, &spec.smooth_terms, locals, demand)?;

    let p_rand: usize = random_blocks.iter().map(|block| block.width).sum();
    let p_smooth = smooth.total_smooth_cols();
    let p_total = p_intercept + p_lin + p_rand + p_smooth;

    // Columns: [intercept | linear | random effects | smooths].
    let linear_ranges = spec
        .linear_terms
        .iter()
        .enumerate()
        .map(|(j, linear)| (linear.name.clone(), p_intercept + j..p_intercept + j + 1))
        .collect::<Vec<_>>();
    let mut random_effect_ranges =
        Vec::<(String, Range<usize>)>::with_capacity(random_blocks.len());
    let mut exchangeable_ranges = Vec::new();
    // The random curves: their columns, levels and covariates.
    let mut curves = Vec::new();
    let mut col_cursor = p_intercept + p_lin;
    for (block, term) in random_blocks.iter().zip(&spec.random_effect_terms) {
        let end = col_cursor + block.width;
        // A term that tolerates an unseen level predicts it from the prior: its
        // levels are draws from that prior. A fixed factor's are not.
        if term.lenient_unseen {
            exchangeable_ranges.push(col_cursor..end);
            if !term.numeric_cols.is_empty() {
                curves.push((col_cursor..end, block.width, term.numeric_cols.clone()));
            }
        }
        random_effect_ranges.push((term.name.clone(), col_cursor..end));
        col_cursor = end;
    }
    for (term, spec) in smooth.terms.iter().zip(&spec.smooth_terms) {
        if spec.basis.is_random_curve() {
            let range = col_cursor + term.coeff_range.start..col_cursor + term.coeff_range.end;
            exchangeable_ranges.push(range.clone());
            if let BasisMetadata::FactorSmooth { group_col, group_levels, .. } = &term.metadata {
                let mut covariates = smooth_term_feature_cols(spec);
                covariates.retain(|column| column != group_col);
                curves.push((range, group_levels.len(), covariates));
            }
        }
    }
    let curve_averages = curves.into_iter().map(|(columns, levels, covariates)| {
        let shares = |columns: &[usize]| columns.iter().any(|column| covariates.contains(column));
        let linear = spec.linear_terms.iter().zip(&linear_ranges);
        let linear = linear.filter(|(term, _)| shares(&term.feature_cols));
        let random = spec.random_effect_terms.iter().zip(&random_effect_ranges);
        let random =
            random.filter(|(term, _)| shares(&term.factor_cols) || shares(&term.numeric_cols));
        let smooths = spec.smooth_terms.iter().zip(&smooth.terms);
        let smooths = smooths.filter(|(term, _)| shares(&smooth_term_feature_cols(term)));
        CurveAverage {
            columns,
            levels,
            described_by: linear
                .map(|(_, (_, range))| range.clone())
                .chain(random.map(|(_, (_, range))| range.clone()))
                .chain(smooths.map(|(_, term)| {
                    col_cursor + term.coeff_range.start..col_cursor + term.coeff_range.end
                }))
                .collect(),
        }
    });
    let curve_averages = curve_averages.collect();

    // One block per term: the n×p matrix is never formed, and the cross products between
    // blocks stay small.
    let mut blocks = Vec::<DesignBlock>::new();
    if p_intercept == 1 {
        blocks.push(DesignBlock::Intercept(n));
    }
    if let Some(lin_block) = linear_block {
        blocks.push(DesignBlock::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(lin_block),
        ));
    }
    for block in &random_blocks {
        blocks.push(block.design()?);
    }
    if p_smooth > 0 {
        blocks.extend(smooth.term_designs.iter().map(|design| match design {
            DesignMatrix::Dense(dense) => DesignBlock::Dense(dense.clone()),
            DesignMatrix::Sparse(sparse) => DesignBlock::Sparse(sparse.clone()),
        }));
    }
    let design = assemble_term_collection_design_matrix(n, blocks)?;

    let mut penalties = Vec::new();
    let mut nullspace_dims = Vec::new();
    let mut penaltyinfo = Vec::new();
    let mut own = |penalty: BlockwisePenalty, nullity: usize, name: Option<String>, info| {
        penaltyinfo.push(PenaltyBlockInfo {
            global_index: penalties.len(),
            termname: name,
            penalty: info,
        });
        penalties.push(penalty);
        nullspace_dims.push(nullity);
    };
    // A ridge is its own matrix, not an accumulated Gram, so it has no factor to carry.
    let ridge_info = |source: String, original_index: usize, effective_rank: usize| {
        ActivePenaltyInfo {
            source: PenaltySource::Other(source),
            original_index,
            effective_rank,
            normalization_scale: 1.0,
            structural_null_frame: None,
            energy_factor: None,
        }
    };
    // Every linear effect has a smoothing parameter of its own, so REML can remove one
    // without the others. Its penalty is the mean squared effect `β²·n⁻¹bᵀb`, which does not
    // depend on the units of `b`. A `bounded()` coefficient instead has a unit ridge on its
    // logit, which has no units, and the bounded fit applies it there.
    //
    // `TermCollectionSpec::random_effect_penalty_index` finds a random effect's ridge in a
    // saved fit by counting the terms that `owns_penalty_block` names here.
    for (j, linear) in spec.linear_terms.iter().enumerate() {
        if !linear.owns_penalty_block() {
            continue;
        }
        let (mass, source) = match linear_function_masses[j] {
            Some(function_mass) => (function_mass, "LinearTermRidge"),
            None => (1.0, BOUNDED_SHRINKAGE_PENALTY_SOURCE),
        };
        let penalty =
            BlockwisePenalty::new(linear_ranges[j].1.clone(), Array2::from_elem((1, 1), mass));
        own(penalty, 0, Some(linear.name.clone()), ridge_info(source.to_string(), j, 1));
    }
    for (j, (block, (name, range))) in random_blocks.iter().zip(&random_effect_ranges).enumerate() {
        let info = ridge_info(format!("RandomEffectRidge({name})"), j, range.len());
        own(block.penalty(range.clone()), 0, Some(name.clone()), info);
    }
    let smooth_start = p_intercept + p_lin + p_rand;
    for term in &smooth.terms {
        let columns = smooth_start + term.coeff_range.start..smooth_start + term.coeff_range.end;
        for active in &term.active_penalties {
            let penalty = BlockwisePenalty::from_active(columns.clone(), active);
            own(penalty, active.nullity, Some(term.name.clone()), active.info.clone());
        }
    }

    let linear_constraints =
        collection_linear_constraints(&spec.linear_terms, p_intercept, &smooth, p_total);

    Ok(TermCollectionDesign {
        design,
        affine_offset,
        penalties,
        nullspace_dims,
        penaltyinfo,
        linear_constraints,
        intercept_range: 0..p_intercept,
        linear_ranges,
        linear_function_masses,
        random_effect_ranges,
        exchangeable_ranges,
        curve_averages,
        random_effect_cells: random_blocks.into_iter().map(|block| block.frozen).collect(),
        smooth,
    })
}

/// Whether the design leads with the global all-ones intercept column: the
/// formula kept its intercept and no anchored end of a smooth sets the level.
pub fn term_collection_has_global_intercept(spec: &TermCollectionSpec) -> bool {
    matches!(spec.level, ModelLevel::Intercept)
        && !spec.smooth_terms.iter().any(|term| anchored_end_sets_the_level(&term.basis))
}

/// Whether any smooth term realizes an inhomogeneous endpoint anchor and thus
/// contributes a fixed affine row offset.
pub fn term_collection_has_nonzero_anchor(spec: &TermCollectionSpec) -> bool {
    spec.smooth_terms
        .iter()
        .any(|term| any_boundary_conditions(&term.basis, &|ends| ends.has_nonzero_anchor()))
}

/// Whether the conditions at the ends of some B-spline of `basis` satisfy `holds`.
fn any_boundary_conditions(
    basis: &SmoothBasisSpec,
    holds: &dyn Fn(&crate::basis::BSplineBoundaryConditions) -> bool,
) -> bool {
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => any_boundary_conditions(inner, holds),
        SmoothBasisSpec::BSpline1D { spec, .. } => holds(&spec.boundary_conditions),
        SmoothBasisSpec::TensorBSpline { spec, .. } => {
            spec.marginalspecs.iter().any(|marginal| holds(&marginal.boundary_conditions))
        }
        SmoothBasisSpec::FactorSmooth { spec } => holds(&spec.marginal.boundary_conditions),
        _ => false,
    }
}

/// Whether an anchored end of this smooth fixes the level of the fitted function. An
/// intercept beside it would float the curve off its pin.
///
/// The curves of a factor `by=` do so for every level. The coefficient of a numeric `by=`
/// and the deviations of a factor smooth are pinned themselves and leave the level free.
pub(crate) fn anchored_end_sets_the_level(basis: &SmoothBasisSpec) -> bool {
    match basis {
        SmoothBasisSpec::ByVariable { by: ByVariableSpec::Numeric, .. }
        | SmoothBasisSpec::FactorSmooth { .. } => false,
        basis => any_boundary_conditions(basis, &|ends| ends.has_anchor()),
    }
}

pub fn build_term_collection_design(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
) -> Result<TermCollectionDesign, BasisError> {
    build_planned_term_collection_design(data, &with_planned_centers(data, spec)?)
}

/// `spec`, checked against the rows it is built on, with its spatial centers chosen.
fn with_planned_centers(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
) -> Result<TermCollectionSpec, BasisError> {
    validate_term_collection_finite_inputs(data, spec)?;
    let planned =
        plan_joint_spatial_centers_for_term_blocks(data, std::slice::from_ref(&spec.smooth_terms))?;
    Ok(TermCollectionSpec {
        smooth_terms: planned.into_iter().flatten().collect(),
        ..spec.clone()
    })
}

/// The design and the affine offset of a fitted spec on new rows, as
/// [`build_term_collection_design`] makes them, without the penalties. A prediction doesn't read
/// those.
pub fn build_term_collection_prediction_design(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
) -> Result<TermCollectionPredictionDesign, BasisError> {
    let full = build_planned_term_collection(
        data,
        &with_planned_centers(data, spec)?,
        SmoothPenaltyDemand::DesignOnly,
    )?;
    let layout = full.column_layout();
    Ok(TermCollectionPredictionDesign {
        design: full.design,
        affine_offset: full.affine_offset,
        layout,
    })
}

/// Which coefficients each term of a fitted spec has.
///
/// It is read from one prediction design on two rows, the smallest and the largest value of each
/// training column, so it is the layout of every such design. A random effect without frozen levels
/// would take its width from these two rows and is refused, as is a range that is not a finite
/// interval.
pub fn frozen_term_collection_layout(
    spec: &TermCollectionSpec,
    training_feature_ranges: &[(f64, f64)],
) -> Result<TermCollectionLayout, BasisError> {
    if let Some(term) = spec
        .random_effect_terms
        .iter()
        .find(|term| term.frozen.is_none())
    {
        crate::bail_invalid_basis!(
            "random-effect term '{}' has no frozen levels, so its coefficient width is not a \
             property of the fitted spec",
            term.name
        );
    }
    let mut anchors = Array2::<f64>::zeros((2, training_feature_ranges.len()));
    for (column, &(lo, hi)) in training_feature_ranges.iter().enumerate() {
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            crate::bail_invalid_basis!(
                "training feature range for column {column} must be a finite interval; got \
                 ({lo:?}, {hi:?})"
            );
        }
        anchors[[0, column]] = lo;
        anchors[[1, column]] = hi;
    }
    Ok(build_term_collection_prediction_design(anchors.view(), spec)?.layout)
}

/// The columns that one term has in [`build_term_collection_prediction_design`], without building
/// the terms that these don't read.
///
/// A smooth reads those that it gives columns up to, and with automatic centers the plan of all
/// centers. A random effect reads its own levels. The affine offset is no column and is not in the
/// result.
pub fn build_term_prediction_columns(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    term: &str,
) -> Result<Array2<f64>, BasisError> {
    let is_linear = spec.linear_terms.iter().any(|linear| linear.name == term);
    let random_effect = spec
        .random_effect_terms
        .iter()
        .find(|effect| effect.name == term);
    let mut kept = vec![false; spec.smooth_terms.len()];
    if !is_linear && random_effect.is_none() {
        let target = spec
            .smooth_terms
            .iter()
            .position(|smooth| smooth.name == term)
            .ok_or_else(|| {
                BasisError::InvalidInput(format!(
                    "term {term:?} is not a linear, random-effect or smooth term of this model"
                ))
            })?;
        let auto_centered = |smooth: &SmoothTermSpec| {
            spatial_term_center_strategy(smooth).is_some_and(center_strategy_is_auto)
        };
        let mut ownership = None;
        let mut pending = vec![target];
        while let Some(idx) = pending.pop() {
            if std::mem::replace(&mut kept[idx], true) {
                continue;
            }
            let smooth = &spec.smooth_terms[idx];
            if let Some(chart) = &smooth.frozen_parametric_residualization {
                pending.extend(chart.owner_terms.iter().copied());
            } else if !smooth_has_frozen_identifiability(smooth) {
                let SmoothStructureAnalysis { term_owners, .. } =
                    ownership.get_or_insert_with(|| analyze_smooth_ownership(&spec.smooth_terms));
                pending.extend(term_owners[idx].iter().copied());
            }
            if auto_centered(smooth) {
                pending.extend(
                    (0..spec.smooth_terms.len())
                        .filter(|&other| auto_centered(&spec.smooth_terms[other])),
                );
            }
        }
    }
    // Kept smooths keep their relative order, so the ownership order and every
    // owner list restricted to them are the full spec's.
    let mut new_index = vec![None; spec.smooth_terms.len()];
    let mut smooth_terms = Vec::new();
    for (idx, smooth) in spec.smooth_terms.iter().enumerate() {
        if kept[idx] {
            new_index[idx] = Some(smooth_terms.len());
            smooth_terms.push(smooth.clone());
        }
    }
    for smooth in &mut smooth_terms {
        if let Some(chart) = smooth.frozen_parametric_residualization.as_mut() {
            for owner in &mut chart.owner_terms {
                *owner = new_index[*owner].expect("a kept smooth's chart owners are kept with it");
            }
        }
    }
    let reduced = TermCollectionSpec {
        linear_terms: spec.linear_terms.clone(),
        random_effect_terms: random_effect.into_iter().cloned().collect(),
        smooth_terms,
        level: spec.level,
    };
    let design = build_term_collection_prediction_design(data, &reduced)?;
    let range = design.layout.term_range(term).ok_or_else(|| {
        BasisError::InvalidInput(format!(
            "term {term:?} has no columns in its restricted design"
        ))
    })?;
    Ok(design.design.extract_columns(&range.collect::<Vec<_>>()))
}

/// Exact analytic derivative of an affine term-collection realization.
#[derive(Debug, Clone)]
pub struct TermCollectionDerivativeDesign {
    /// `∂design(x)/∂x_c`, aligned column-for-column with the value design.
    pub design: Array2<f64>,
    /// `∂affine_offset(x)/∂x_c` on the same rows.
    pub affine_offset: Array1<f64>,
}

impl TermCollectionDerivativeDesign {
    /// Evaluate `∂affine_offset/∂x_c + (∂design/∂x_c) * beta`.
    pub fn apply(&self, beta: ArrayView1<'_, f64>) -> Result<Array1<f64>, BasisError> {
        if beta.len() != self.design.ncols() {
            crate::bail_dim_basis!(
                "term-collection derivative coefficient length {} does not match design width {}",
                beta.len(),
                self.design.ncols()
            );
        }
        if self.affine_offset.len() != self.design.nrows() {
            crate::bail_dim_basis!(
                "term-collection derivative affine offset has {} rows but derivative design has {}",
                self.affine_offset.len(),
                self.design.nrows()
            );
        }
        if beta.iter().any(|value| !value.is_finite())
            || self.affine_offset.iter().any(|value| !value.is_finite())
        {
            crate::bail_invalid_basis!(
                "term-collection derivative coefficients and affine offset must be finite"
            );
        }
        Ok(self.design.dot(&beta.to_owned()) + &self.affine_offset)
    }
}

/// The derivative of [`build_term_collection_design`] by a covariate, exactly: `D = ∂design/∂x_c`
/// and `d = ∂affine_offset/∂x_c` on the same rows. The derivative of the fitted function is
/// `d + D·β` (#1120, #2297).
///
/// A smooth has the design `B(x)·M` with the chart `M` in its metadata, and so the derivative
/// `B'(x)·M`. The intercept, random effects and terms without `x_c` have 0, and a product of
/// variables follows the product rule.
///
/// Smooths of `x_c` have to be [`SmoothBasisSpec::BSpline1D`] and not periodic. Any other basis of
/// `x_c` is an error, never an approximation.
pub fn build_term_collection_derivative_design(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    deriv_col: usize,
) -> Result<TermCollectionDerivativeDesign, BasisError> {
    if deriv_col >= data.ncols() {
        return Err(BasisError::InvalidInput(format!(
            "average-derivative column {deriv_col} out of range for data with {} columns",
            data.ncols()
        )));
    }

    // The value design fixes the exact column layout and carries every term's
    // realized identifiability transform in its metadata. Reusing it guarantees
    // the derivative design aligns column-for-column with the fitted β.
    let value = build_term_collection_design(data, spec)?;
    let n = data.nrows();
    let p_total = value.design.ncols();
    let mut d = Array2::<f64>::zeros((n, p_total));
    let mut affine_derivative = Array1::<f64>::zeros(n);

    // Global layout: [intercept | linear | random_effects | smooth].
    let p_intercept = value.intercept_range.len();
    let p_lin = spec.linear_terms.len();
    let p_rand: usize = value
        .random_effect_ranges
        .iter()
        .map(|(_, range)| range.len())
        .sum();

    // Intercept column: constant ⇒ derivative 0 (already zero).

    // Linear terms: analytic product rule for the realized design column.
    for (j, linear) in spec.linear_terms.iter().enumerate() {
        let derivative = column_product_derivative(data, &linear.feature_cols, deriv_col)?;
        if let Some(column) = derivative {
            d.column_mut(p_intercept + j).assign(&column);
        }
    }
    // The effects of the levels of a factor are constant in every numeric column, their slopes
    // are not.
    for (term, (_, range)) in spec.random_effect_terms.iter().zip(&value.random_effect_ranges) {
        if let Some(product) = column_product_derivative(data, &term.numeric_cols, deriv_col)? {
            let block = build_random_effect_block(data, term)?;
            d.slice_mut(s![.., range.clone()]).assign(&block.columns(product.view()));
        }
    }

    // Smooth terms: differentiate the basis of any term over `deriv_col`.
    let smooth_start = p_intercept + p_lin + p_rand;
    if value.smooth.terms.len() != spec.smooth_terms.len() {
        return Err(BasisError::InvalidInput(format!(
            "average-derivative design: value build produced {} smooth terms but spec has {}",
            value.smooth.terms.len(),
            spec.smooth_terms.len()
        )));
    }
    for (idx, termspec) in spec.smooth_terms.iter().enumerate() {
        let term_value = &value.smooth.terms[idx];
        let feature_cols = smooth_term_feature_cols(termspec);
        if !feature_cols.contains(&deriv_col) {
            // Term does not involve the differentiated covariate ⇒ zero columns.
            continue;
        }
        let (block, term_affine_derivative) = smooth_term_first_derivative_block(
            data,
            termspec,
            term_value,
            deriv_col,
            &spec.linear_terms,
            &spec.smooth_terms,
            &value.smooth.terms,
        )?;
        let range = (term_value.coeff_range.start + smooth_start)
            ..(term_value.coeff_range.end + smooth_start);
        if block.ncols() != range.len() {
            return Err(BasisError::DimensionMismatch(format!(
                "average-derivative design: smooth term '{}' derivative block has {} columns \
                 but the fitted block spans {}",
                termspec.name,
                block.ncols(),
                range.len()
            )));
        }
        d.slice_mut(s![.., range]).assign(&block);
        if let Some(term_offset) = term_affine_derivative {
            if term_offset.len() != n {
                return Err(BasisError::DimensionMismatch(format!(
                    "average-derivative design: smooth term '{}' affine derivative has {} rows but the data has {n}",
                    termspec.name,
                    term_offset.len()
                )));
            }
            affine_derivative += &term_offset;
        }
    }

    Ok(TermCollectionDerivativeDesign {
        design: d,
        affine_offset: affine_derivative,
    })
}

/// The derivative of [`column_product`] in the column `deriv_col`, by the product rule, or
/// `None` where that column is not a factor.
fn column_product_derivative(
    data: ArrayView2<'_, f64>,
    cols: &[usize],
    deriv_col: usize,
) -> Result<Option<Array1<f64>>, BasisError> {
    if !cols.contains(&deriv_col) {
        return Ok(None);
    }
    let mut derivative = Array1::<f64>::zeros(data.nrows());
    for position in (0..cols.len()).filter(|&position| cols[position] == deriv_col) {
        let mut others = cols.to_vec();
        others.remove(position);
        derivative += &column_product(data, &others)?;
    }
    Ok(Some(derivative))
}

/// The derivative by `deriv_col` of one smooth's columns: `B'(x)·M − C'(x)·R`, with the chart `M`
/// in its metadata. `X·T − C·R` is what a smooth has that gives up columns `C` of other terms
/// (#2747). `R` is from the training rows, `C` is made on these rows and moves with `x`.
///
/// `linear_terms`, `smooth_specs` and `smooth_values` are those of the whole collection, so that
/// the smooths in `C` can be differentiated here too.
fn smooth_term_first_derivative_block(
    data: ArrayView2<'_, f64>,
    termspec: &SmoothTermSpec,
    term_value: &SmoothTerm,
    deriv_col: usize,
    linear_terms: &[LinearTermSpec],
    smooth_specs: &[SmoothTermSpec],
    smooth_values: &[SmoothTerm],
) -> Result<(Array2<f64>, Option<Array1<f64>>), BasisError> {
    let feature_col = match &termspec.basis {
        SmoothBasisSpec::BSpline1D { feature_col, .. } => *feature_col,
        other => {
            return Err(BasisError::InvalidInput(format!(
                "analytic average-derivative design only supports non-periodic 1-D B-spline \
                 smooths over the differentiated covariate; term '{}' uses unsupported basis {}",
                termspec.name,
                other.structural_kind()
            )));
        }
    };
    if feature_col != deriv_col {
        // The caller only dispatches here when `deriv_col` is one of the term's
        // feature columns, and a `BSpline1D` term has exactly one. This guards
        // the invariant rather than trusting it silently.
        return Err(BasisError::InvalidInput(format!(
            "analytic average-derivative design: B-spline term '{}' is over column {feature_col}, \
             not the differentiated column {deriv_col}",
            termspec.name
        )));
    }

    let (knots, degree, transform, anchor_offset_coeffs) = match &term_value.metadata {
        BasisMetadata::Curve {
            functions: CurveFunctions::Open { knots, degree },
            identifiability_transform,
            anchor_offset_coeffs,
        } => (
            knots,
            *degree,
            identifiability_transform.as_ref(),
            anchor_offset_coeffs.as_ref(),
        ),
        BasisMetadata::Curve { functions: CurveFunctions::Periodic { .. }, .. } => {
            return Err(BasisError::InvalidInput(format!(
                "analytic average-derivative design does not support periodic/cyclic B-spline \
                 term '{}'",
                termspec.name
            )));
        }
        other => {
            return Err(BasisError::InvalidInput(format!(
                "analytic average-derivative design expected B-spline metadata for term '{}', \
                 found {other:?}",
                termspec.name
            )));
        }
    };

    // Raw B-spline basis FIRST DERIVATIVE on the frozen knot geometry.
    let (deriv_basis_arc, _) = crate::basis::create_basis::<crate::basis::Dense>(
        data.column(deriv_col),
        crate::basis::KnotSource::Provided(knots.view()),
        degree,
        crate::basis::BasisOptions::first_derivative(),
    )?;
    let deriv_basis = deriv_basis_arc.as_ref();

    let affine_derivative = match anchor_offset_coeffs {
        Some(beta_p) => {
            if deriv_basis.ncols() != beta_p.len() {
                return Err(BasisError::DimensionMismatch(format!(
                    "B-spline term '{}': raw derivative basis has {} columns but the affine anchor lift has {} coefficients",
                    termspec.name,
                    deriv_basis.ncols(),
                    beta_p.len()
                )));
            }
            Some(deriv_basis.dot(beta_p))
        }
        None => None,
    };

    // Push the basis derivative through the SAME frozen linear chart the value
    // design used. The fixed affine channel remains separate and is returned
    // above, so neither channel is mistaken for a fitted coefficient.
    let block = match transform {
        Some(z) => {
            if deriv_basis.ncols() != z.nrows() {
                return Err(BasisError::DimensionMismatch(format!(
                    "B-spline term '{}': raw derivative basis has {} columns but the frozen \
                     identifiability transform has {} rows",
                    termspec.name,
                    deriv_basis.ncols(),
                    z.nrows()
                )));
            }
            gam_linalg::faer_ndarray::fast_ab(deriv_basis, z)
        }
        None => deriv_basis.to_owned(),
    };
    // The value block is `X·T − C·R` whenever the collection residualized this
    // term (#2747). `M` above already carries `T`; the correction's derivative
    // `C'·R` is the half `M` cannot absorb.
    let block = match term_value.collection_gauge.as_ref().map(|gauge| &gauge.chart) {
        None => block,
        Some(chart) => {
            let constraint_derivative = constraint_block_first_derivative(
                data,
                termspec,
                chart,
                deriv_col,
                linear_terms,
                smooth_specs,
                smooth_values,
            )?;
            if constraint_derivative.ncols() != chart.correction.nrows()
                || chart.correction.ncols() != block.ncols()
            {
                return Err(BasisError::DimensionMismatch(format!(
                    "B-spline term '{}': constraint-block derivative has {} columns and the \
                     derivative block {} columns, but the frozen row-space correction is {}x{}",
                    termspec.name,
                    constraint_derivative.ncols(),
                    block.ncols(),
                    chart.correction.nrows(),
                    chart.correction.ncols()
                )));
            }
            block - constraint_derivative.dot(&chart.correction)
        }
    };
    Ok((block, affine_derivative))
}

/// `∂C/∂x_{deriv_col}` in the order of `build_constraint_block`: the parametric block, if there is
/// one, and then the smooths that the chart names.
///
/// The parametric block is `[1 | products]` ([`parametric_products`]), or `[1_g | x·1_g …]` for the
/// level of a factor ([`factor_by_level_slope_axes`]), where `1_g` does not depend on `x`. The
/// smooths go through [`smooth_term_first_derivative_block`], which refuses what it can't
/// differentiate.
fn constraint_block_first_derivative(
    data: ArrayView2<'_, f64>,
    termspec: &SmoothTermSpec,
    chart: &ParametricResidualizationChart,
    deriv_col: usize,
    linear_terms: &[LinearTermSpec],
    smooth_specs: &[SmoothTermSpec],
    smooth_values: &[SmoothTerm],
) -> Result<Array2<f64>, BasisError> {
    let n = data.nrows();
    let mut blocks = Vec::<Array2<f64>>::new();
    if chart.has_parametric_block {
        if let Some(indicator) = factor_by_level_indicator(data, termspec)? {
            let slope_axes = factor_by_level_slope_axes(linear_terms, termspec);
            let mut derivative = Array2::<f64>::zeros((n, 1 + slope_axes.len()));
            for (j, &axis) in slope_axes.iter().enumerate() {
                if axis == deriv_col {
                    derivative.column_mut(j + 1).assign(&indicator);
                }
            }
            blocks.push(derivative);
        } else {
            let products = parametric_products(linear_terms, termspec);
            let mut derivative = Array2::<f64>::zeros((n, 1 + products.len()));
            for (j, cols) in products.iter().enumerate() {
                if let Some(column) = column_product_derivative(data, cols, deriv_col)? {
                    derivative.column_mut(j + 1).assign(&column);
                }
            }
            blocks.push(derivative);
        }
    }
    for &owner_idx in &chart.owner_terms {
        let (Some(owner_spec), Some(owner_value)) =
            (smooth_specs.get(owner_idx), smooth_values.get(owner_idx))
        else {
            return Err(BasisError::InvalidInput(format!(
                "term '{}' is residualized against owner term {owner_idx}, which is not in the \
                 collection",
                termspec.name
            )));
        };
        let width = owner_value.coeff_range.len();
        if !smooth_term_feature_cols(owner_spec).contains(&deriv_col) {
            blocks.push(Array2::zeros((n, width)));
            continue;
        }
        let (owner_block, _) = smooth_term_first_derivative_block(
            data,
            owner_spec,
            owner_value,
            deriv_col,
            linear_terms,
            smooth_specs,
            smooth_values,
        )?;
        if owner_block.ncols() != width {
            return Err(BasisError::DimensionMismatch(format!(
                "owner term '{}' derivative block has {} columns but its realized block spans {width}",
                owner_spec.name,
                owner_block.ncols()
            )));
        }
        blocks.push(owner_block);
    }
    let total: usize = blocks.iter().map(|block| block.ncols()).sum();
    let mut out = Array2::<f64>::zeros((n, total));
    let mut col_start = 0usize;
    for block in &blocks {
        let col_end = col_start + block.ncols();
        out.slice_mut(s![.., col_start..col_end]).assign(block);
        col_start = col_end;
    }
    Ok(out)
}

/// The columns `C` a new smooth gives up to other terms of the model, and the chart `T` that
/// keeps its block orthogonal to them. `None` when no other term carries anything of it.
///
/// Columns inside the span of the smooth are given up by deleting those directions of its
/// coefficients, which costs nothing: the other terms keep the functions. Columns outside it
/// are projected out of the rows, `X − C(CᵀC)⁻CᵀX`, because a deletion would take functions
/// that no other term has (#2747). `T` is chosen here, once, on the rows of the fit. Chosen
/// again at every value of a length scale, its eigenvectors would be part of the criterion
/// (#2760).
fn new_collection_frame(
    data: ArrayView2<'_, f64>,
    linear_terms: &[LinearTermSpec],
    termspec: &SmoothTermSpec,
    owners: Vec<(usize, &DesignMatrix)>,
    local: &BasisBuildResult,
) -> Result<Option<(Array2<f64>, ParametricResidualizationChart)>, BasisError> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    // Relative cross product above which two blocks share columns.
    const OVERLAP_REL_RESIDUAL_TOL: f64 = 1e-10;
    let basis = &termspec.basis;
    let (owner_terms, owner_blocks): (Vec<_>, Vec<_>) = owners
        .into_par_iter()
        .map(|(idx, block)| {
            design_cross_relative_residual(&local.design, block).map(|rel| (idx, block, rel))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|(.., rel)| *rel > OVERLAP_REL_RESIDUAL_TOL)
        .map(|(idx, block, _)| (idx, block))
        .unzip();
    let by_level = factor_by_level_gate(termspec).is_some();
    let has_parametric_block = by_level
        || smooth_requires_parametric_orthogonality(basis)
        || !parametric_products(linear_terms, termspec).is_empty();
    let block =
        build_constraint_block(data, linear_terms, termspec, has_parametric_block, &owner_blocks)?;
    if block.ncols() == 0 {
        return Ok(None);
    }
    let projector = FixedRowSpaceProjector::from_constraint_block(block.view())?;
    let delete = projector.is_spanned_by(&local.design)?;
    // Such a smooth may keep no coefficient at all, because other terms carry the whole block:
    // the factor and the slopes of its levels do for a `by=` level, other smooths for the
    // directions deleted in their favour.
    let block_is_owned = by_level || (delete && !owner_terms.is_empty());
    let frame = if delete {
        coefficients_orthogonal_to(&local.design, block.view())
    } else {
        Ok(Array2::eye(local.design.ncols()))
    };
    let chart = frame.and_then(|frame| {
        penalty_balanced_collection_chart(
            &local.design,
            &projector,
            block_is_owned,
            frame,
            &local.active_penalties,
            &termspec.name,
        )
    });
    let coefficient_transform = match chart {
        Err(BasisError::ConstraintNullspaceCollapsed { .. }) if block_is_owned => {
            Array2::zeros((local.design.ncols(), 0))
        }
        chart => along_penalty_axes(chart?, &local.active_penalties)?,
    };
    let correction = Array2::zeros((block.ncols(), coefficient_transform.ncols()));
    let chart = ParametricResidualizationChart {
        owner_terms,
        has_parametric_block,
        coefficient_transform,
        correction,
        correction_is_stale: true,
    };
    Ok(Some((block, chart)))
}

/// The coordinates of a smooth in its collection: the directions in the span of `frame` that the
/// rows see or a penalty charges.
///
/// A direction that neither sees goes. One that only a penalty charges stays: a spline in a gap of
/// the data, or outside the range of one level of a factor. The penalty says how the curve runs
/// there. Without that spline the curve would fall to 0 in the gap, and the roughness would charge
/// the straight line that the data show.
///
/// The chart is made once, and all later length scales of the term are read in it, with the ranks
/// of its penalties checked against `n·ε·λ_max`. So it must not make a penalty's spectrum wider
/// than it is. With
///
/// `G = (P_C X F)ᵀ(P_C X F)`, `P_k = Fᵀ S_k F`, `M = G + ‖G‖₂ Σ_k P_k/‖P_k‖₂`, `M = VΛVᵀ`,
///
/// it is `T = F V Λ^{-1/2}` over the `Λ` above the rounding of `M`, so that `TᵀMT = I`:
///
/// * **Design.** `TᵀGT ≤ I`, so no column has more than unit energy. `F Λ_G^{-1/2}` instead makes a
///   spline in a gap of the data huge at a new row there.
/// * **Penalties.** `λ_max(TᵀP_kT) ≤ ‖P_k‖₂/‖G‖₂`, and with `K` penalties
///   `λ_j(TᵀP_kT) ≥ λ_j(P_k)/((1+K)‖G‖₂)` by Courant and Fischer. So the relative spectrum shrinks
///   by at most `1/(1+K)`, and a rank that the frame resolves stays resolved.
/// * **Collinear columns.** At a long length scale kernel columns become equal, and design and
///   penalties are both small in some direction. `M` is small there too, so the penalty is measured
///   against that. In the orthonormal frame a Matérn penalty had `1.2e-21` against a band of
///   `1.3e-14` there, and every longer length scale was refused (gam#3502, #3344).
///
/// `T` depends neither on the scales of the design and of each penalty nor on the basis of the
/// span. Without a penalty it is an orthonormal frame of what the rows see.
///
/// When `G` is only the rounding of `P_C X F`, other terms fit everything that this one can, such
/// as the smooth of a factor level with one row. It keeps no coefficient then.
fn penalty_balanced_collection_chart(
    design_local: &DesignMatrix,
    projector: &FixedRowSpaceProjector,
    block_is_owned: bool,
    frame: Array2<f64>,
    active_penalties: &[ActivePenalty],
    termname: &str,
) -> Result<Array2<f64>, BasisError> {
    use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_atb};
    let p = design_local.ncols();
    if frame.ncols() == 0 {
        return Ok(frame);
    }
    let top_eigenvalue = |matrix: &Array2<f64>| -> Result<f64, BasisError> {
        if matrix.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!(
                "collection chart for term '{termname}': a penalty or the design is not finite on the kept span"
            );
        }
        let eigenvalues =
            matrix.eigenvalues(faer::Side::Lower).map_err(BasisError::LinalgError)?;
        Ok(eigenvalues.iter().copied().fold(0.0_f64, f64::max))
    };
    let symmetrized = |matrix: Array2<f64>| (&matrix + &matrix.t()) * 0.5;
    let mut penalty_sum = Array2::<f64>::zeros((frame.ncols(), frame.ncols()));
    for penalty in active_penalties {
        if penalty.matrix.dim() != (p, p) {
            gam_problem::bail_dim_basis!(
                "collection chart for term '{termname}': a penalty is {}x{} but the design has {p} columns",
                penalty.matrix.nrows(),
                penalty.matrix.ncols()
            );
        }
        let restricted = symmetrized(fast_atb(&frame, &fast_ab(&penalty.matrix, &frame)));
        let norm = top_eigenvalue(&restricted)?;
        // A penalty that is 0 on the span leaves the rounding of `FᵀSF` there, up to
        // `γ_{2p}·‖S‖_F`. Divided by its own largest eigenvalue it would count like a real one:
        // `y ~ s(x) + te(x, z)` got an `M` with the eigenvalue −3.48. So it is left out.
        let full_norm = penalty.matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
        let congruence_band = gam_linalg::roundoff::accumulation_growth(2 * p) * full_norm;
        if norm > congruence_band {
            penalty_sum.scaled_add(1.0 / norm, &restricted);
        }
    }
    let realized = apply_smooth_transform_to_design(design_local.clone(), &frame, termname)?;
    let gram = projector.complement_gram(&realized)?;
    let design_scale = top_eigenvalue(&gram)?;
    // Each entry of `P_C X F` accumulates over `p` columns and `n` rows of `X`.
    let rounding = gam_linalg::roundoff::accumulation_growth(2 * (p + realized.nrows()));
    if block_is_owned && design_scale.sqrt() <= rounding * design_frobenius_norm(design_local)? {
        return Ok(Array2::zeros((p, 0)));
    }
    let metric = &gram + &(penalty_sum * design_scale);
    let mut balance = positive_spectral_frame_from_gram(&metric)?;
    if !active_penalties.is_empty() {
        let image = fast_ab(&metric, &balance);
        for (mut column, image) in balance.columns_mut().into_iter().zip(image.columns()) {
            let eigenvalue = column.dot(&image);
            column /= eigenvalue.sqrt();
        }
    }
    Ok(fast_ab(&frame, &balance))
}

/// `T·Q`, with the orthogonal `Q` in which a smooth's roughness and its ridge are diagonal. What
/// [`penalty_balanced_collection_chart`] says of `T` holds for every `Q`.
///
/// The fit reads the spectrum of the penalties at every set of strengths. Of diagonal ones it reads
/// it off, others it decomposes each time. The ridge acts on the functions that the roughness
/// leaves free and on no others, so both have one set of axes. A smooth with more than one
/// curvature has none in general and keeps `T`.
fn along_penalty_axes(
    transform: Array2<f64>,
    active_penalties: &[ActivePenalty],
) -> Result<Array2<f64>, BasisError> {
    use gam_linalg::faer_ndarray::{FaerLinalgError, FaerSvd, fast_ab, rrqr_nullspace_basis};
    let mut curvatures =
        active_penalties.iter().filter(|penalty| penalty.info.source.is_curvature());
    let (Some(roughness), None) = (curvatures.next(), curvatures.next()) else {
        return Ok(transform);
    };
    if transform.ncols() == 0 {
        return Ok(transform);
    }
    let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
    let in_chart = |penalty: &ActivePenalty| {
        penalty.quadratic("smooth penalty")?.restricted(&gauge, "restricted smooth penalty")
    };
    // `span·V`, on which the penalty of `factor` is diagonal.
    let turned = |span: Array2<f64>, factor: &Array2<f64>| -> Result<Array2<f64>, BasisError> {
        if span.ncols() == 0 {
            return Ok(span);
        }
        let on_span = fast_ab(factor, &span);
        // The right factor is complete only where every column has a row.
        let mut rows = Array2::<f64>::zeros((on_span.nrows().max(span.ncols()), span.ncols()));
        rows.slice_mut(s![..on_span.nrows(), ..]).assign(&on_span);
        let (_, _, right) = rows.svd(false, true).map_err(BasisError::LinalgError)?;
        let right = right.ok_or(BasisError::LinalgError(FaerLinalgError::SvdNoConvergence {
            context: "axes of a smooth's penalty: no right singular vectors",
        }))?;
        Ok(fast_ab(&span, &right.t()))
    };
    let roughness = in_chart(roughness)?;
    let axes = match crate::basis::free_functions(&roughness)? {
        None => turned(Array2::eye(transform.ncols()), roughness.factor())?,
        Some(free) => {
            let (charged, _) = rrqr_nullspace_basis(&free).map_err(BasisError::LinalgError)?;
            let ridge = active_penalties
                .iter()
                .find(|penalty| penalty.info.source == PenaltySource::DoublePenaltyNullspace)
                .map(in_chart)
                .transpose()?;
            let free = match ridge {
                Some(ridge) => turned(free, ridge.factor())?,
                None => free,
            };
            let charged = turned(charged, roughness.factor())?;
            let mut axes = Array2::<f64>::zeros((free.nrows(), charged.ncols() + free.ncols()));
            axes.slice_mut(s![.., ..charged.ncols()]).assign(&charged);
            axes.slice_mut(s![.., charged.ncols()..]).assign(&free);
            axes
        }
    };
    Ok(fast_ab(&transform, &axes))
}

/// A smooth's own build in the place its collection has for it: the block `X·T − C·R`, and its
/// metadata, penalties and shape rows in the same coefficients.
///
/// The fit, its replay on new rows and every step of a search over the term's own basis
/// parameters come here, so they build one model.
fn place_in_collection(
    termspec: &SmoothTermSpec,
    mut local: BasisBuildResult,
    shape_rows: Option<LinearInequalityConstraints>,
    frame: Option<(Array2<f64>, ParametricResidualizationChart)>,
    demand: SmoothPenaltyDemand,
) -> Result<(DesignMatrix, SmoothTerm), BasisError> {
    let name = &termspec.name;
    let mut design = local.design;
    let collection_gauge = match frame {
        None => None,
        Some((constraint_block, mut chart)) => {
            let transform = &chart.coefficient_transform;
            if design.ncols() != transform.nrows() {
                gam_problem::bail_dim_basis!(
                    "smooth term '{name}' has {} columns, but its place in the model was made for {}",
                    design.ncols(),
                    transform.nrows()
                );
            }
            design = apply_smooth_transform_to_design(design, transform, name)?;
            let follows = !chart.owner_terms.is_empty() && demand == SmoothPenaltyDemand::Realize;
            let own_columns = follows.then(|| design.clone());
            let block = constraint_block.view();
            if chart.correction_is_stale {
                (design, chart.correction) = orthogonal_rest(design, block, name)?;
                chart.correction_is_stale = false;
            } else {
                design =
                    subtract_row_space_correction(design, block, chart.correction.view(), name)?;
            }
            Some(SmoothCollectionGauge {
                constraint_block,
                chart,
                own_columns,
                // The basis's own, before `T` is composed onto it below.
                local_identifiability_transform: chart_slot(&mut local.metadata)
                    .and_then(|chart| chart.clone()),
            })
        }
    };
    let transform = collection_gauge.as_ref().map(|gauge| &gauge.chart.coefficient_transform);
    let metadata = with_identifiability_transform(local.metadata, transform)?;
    let (active_penalties, dropped_penalties) = match demand {
        SmoothPenaltyDemand::Realize => penalties_in_collection_chart(
            termspec,
            local.active_penalties,
            local.dropped_penalties,
            transform,
            &metadata,
        )?,
        SmoothPenaltyDemand::DesignOnly => (Vec::new(), Vec::new()),
    };
    let linear_constraints_local = shape_rows.map(|mut rows| {
        if let Some(transform) = transform {
            rows.a = rows.a.dot(transform);
        }
        rows
    });
    let term = SmoothTerm {
        name: name.clone(),
        coeff_range: 0..design.ncols(),
        shape: termspec.shape.clone(),
        active_penalties,
        dropped_penalties,
        metadata,
        linear_constraints_local,
        collection_gauge,
    };
    Ok((design, term))
}

/// Put a rebuild of one smooth, such as one at a new length scale, back into its collection.
///
/// `gauge` is what the collection recorded for the term. `R` follows the new design; `C` and
/// `T` stay.
pub fn place_smooth_term(
    termspec: &SmoothTermSpec,
    local: BasisBuildResult,
    gauge: Option<&SmoothCollectionGauge>,
) -> Result<(DesignMatrix, SmoothTerm), BasisError> {
    let frame = gauge.map(|gauge| {
        let mut chart = gauge.chart.clone();
        chart.correction_is_stale = true;
        (gauge.constraint_block.clone(), chart)
    });
    let shape_rows = shape_constraint_rows(termspec, &local)?;
    place_in_collection(termspec, local, shape_rows, frame, SmoothPenaltyDemand::Realize)
}

/// Place those smooths again that gave up columns to one that `moved`, directly or through another.
///
/// The fit after a search builds every smooth anew, and each one leaves out what the earlier ones
/// have at the length scales found. With this every trial of the search has the columns of that
/// fit. `X·T` and the penalties of these smooths stay.
pub fn place_followers(
    termspecs: &[SmoothTermSpec],
    smooth: &mut SmoothDesign,
    moved: &[usize],
) -> Result<(), BasisError> {
    let mut moved: BTreeSet<usize> = moved.iter().copied().collect();
    for idx in analyze_smooth_ownership(termspecs).ownership_order {
        let Some(gauge) = &smooth.terms[idx].collection_gauge else { continue };
        let owners = &gauge.chart.owner_terms;
        if owners.iter().all(|owner| !moved.contains(owner)) {
            continue;
        }
        let name = &termspecs[idx].name;
        let Some(own_columns) = gauge.own_columns.clone() else {
            crate::bail_invalid_basis!(
                "smooth term '{name}' gave up columns to a smooth that moved, and its own ones \
                 were not kept"
            );
        };
        let mut block = gauge.constraint_block.clone();
        let mut end = block.ncols();
        for owner in owners.iter().rev() {
            let design = &smooth.term_designs[*owner];
            let start = end - design.ncols();
            if moved.contains(owner) {
                copy_design(design, block.slice_mut(s![.., start..end]))?;
            }
            end = start;
        }
        let (design, correction) = orthogonal_rest(own_columns, block.view(), name)?;
        smooth.term_designs[idx] = design;
        if let Some(gauge) = &mut smooth.terms[idx].collection_gauge {
            gauge.constraint_block = block;
            gauge.chart.correction = correction;
        }
        moved.insert(idx);
    }
    Ok(())
}

/// Place every smooth, and add up their fixed offsets.
///
/// A smooth gives up the intercept and the products of its variables that linear terms carry,
/// and what it shares with the smooths it contains. Those come first and keep their columns,
/// so a broader smooth fits only what they leave. A shaped smooth gives up nothing, because its
/// constraints are written in its own coefficients.
///
/// A frozen smooth decides nothing. Its chart names the owners, and only `C` is made on the
/// new rows: which owners share columns with it was a fact of the training rows (#978).
fn place_smooth_terms(
    data: ArrayView2<'_, f64>,
    linear_terms: &[LinearTermSpec],
    termspecs: &[SmoothTermSpec],
    locals: Vec<BasisBuildResult>,
    demand: SmoothPenaltyDemand,
) -> Result<(SmoothDesign, Array1<f64>), BasisError> {
    let SmoothStructureAnalysis { ownership_order, term_owners } =
        analyze_smooth_ownership(termspecs);
    let mut affine_offset = Array1::<f64>::zeros(data.nrows());
    let mut locals: Vec<_> = locals.into_iter().map(Some).collect();
    let mut placed: Vec<Option<(DesignMatrix, SmoothTerm)>> = vec![None; termspecs.len()];
    for idx in ownership_order {
        let termspec = &termspecs[idx];
        let local = locals[idx].take().expect("the ownership order has every smooth once");
        if let Some(offset) = &local.affine_offset {
            affine_offset += offset;
        }
        let shape_rows = shape_constraint_rows(termspec, &local)?;
        let owner = |&owner: &usize| match placed.get(owner) {
            Some(Some((design, _))) => Ok((owner, design)),
            _ => Err(BasisError::InvalidInput(format!(
                "smooth term '{}' gives up columns to smooth {owner}, which does not come before it",
                termspec.name
            ))),
        };
        let frame = match &termspec.frozen_parametric_residualization {
            Some(chart) => {
                let owners: Vec<(usize, &DesignMatrix)> =
                    chart.owner_terms.iter().map(owner).collect::<Result<_, _>>()?;
                let owners: Vec<_> = owners.into_iter().map(|(_, design)| design).collect();
                let leads = chart.has_parametric_block;
                let block = build_constraint_block(data, linear_terms, termspec, leads, &owners)?;
                Some((block, chart.clone()))
            }
            None if smooth_has_frozen_identifiability(termspec) || shape_rows.is_some() => None,
            None => {
                let owners = term_owners[idx].iter().map(owner).collect::<Result<_, _>>()?;
                let frame = new_collection_frame(data, linear_terms, termspec, owners, &local)?;
                if frame.is_some() && demand == SmoothPenaltyDemand::DesignOnly {
                    crate::bail_invalid_basis!(
                        "smooth term '{}' shares columns with other terms, and its saved spec does not say how they were divided",
                        termspec.name
                    );
                }
                frame
            }
        };
        placed[idx] = Some(place_in_collection(termspec, local, shape_rows, frame, demand)?);
    }
    let mut smooth = SmoothDesign {
        term_designs: Vec::with_capacity(termspecs.len()),
        terms: Vec::with_capacity(termspecs.len()),
    };
    let mut start = 0;
    for slot in placed {
        let (design, mut term) = slot.expect("the ownership order has every smooth once");
        let end = start + design.ncols();
        term.coeff_range = start..end;
        start = end;
        smooth.term_designs.push(design);
        smooth.terms.push(term);
    }
    Ok((smooth, affine_offset))
}

/// The B-spline spec of a 1-D B-spline term, bare or under a `by=` wrapper,
/// which `penalties_in_collection_chart` charges the null ridge from.
fn bspline_null_ridge_request(
    termspec: &SmoothTermSpec,
) -> Option<&crate::basis::BSplineBasisSpec> {
    let basis = match &termspec.basis {
        SmoothBasisSpec::ByVariable { inner, .. } => inner.as_ref(),
        basis => basis,
    };
    match basis {
        SmoothBasisSpec::BSpline1D { spec, .. } => Some(spec),
        _ => None,
    }
}

/// A smooth term's penalty set in its collection's coefficient chart: the active
/// blocks, and the dropped ones following `local_dropped`.
///
/// A block's factor goes through the chart, not its matrix. Where the chart is far from orthogonal,
/// what rounding took from a matrix came back as an error of 0.56 (#2895).
fn penalties_in_collection_chart(
    termspec: &SmoothTermSpec,
    active_penalties: Vec<ActivePenalty>,
    local_dropped: Vec<DroppedPenaltyInfo>,
    transform: Option<&Array2<f64>>,
    placed_metadata: &BasisMetadata,
) -> Result<(Vec<ActivePenalty>, Vec<DroppedPenaltyInfo>), BasisError> {
    let Some(transform) = transform else {
        return Ok((active_penalties, local_dropped));
    };
    let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
    let mut candidates = penalty_candidates_under_collection_gauge(&active_penalties, &gauge)?;
    if termspec.basis.is_sum_to_zero_factor_smooth() {
        crate::basis::project_null_ridges(&mut candidates)?;
    } else {
        crate::basis::rebuild_null_ridges(&mut candidates)?;
    }
    // The ridge of a one-dimensional smooth belongs to the chart it is placed in,
    // and the frozen replay builds it there; so does the fit.
    let candidates = match bspline_null_ridge_request(termspec) {
        Some(spec) => {
            crate::basis::with_placed_curve_ridge(
                candidates,
                spec,
                placed_metadata,
            )?
        }
        None => candidates,
    };
    let candidates = candidates
        .into_iter()
        .map(|candidate| PenaltyCandidate { matrix: candidate.matrix.on_axes(), ..candidate })
        .collect();
    // `filter_penalty_candidates` counts from 0, but its input are the active penalties of the
    // smooth's own build, whose dropped ones are in `local_dropped` (#2817).
    let build_numbering: Vec<usize> = active_penalties
        .iter()
        .map(|penalty| penalty.info.original_index)
        .collect();
    let filtered =
        filter_penalty_candidates(candidates)?.with_build_numbering(&build_numbering)?;
    let mut dropped = local_dropped;
    dropped.extend(filtered.dropped);
    Ok((filtered.active, dropped))
}

/// Largest relative residual tolerated before a constrained design is rejected
/// as not orthogonal to its constraint block.
const ORTHOGONALITY_REL_RESIDUAL_TOL: f64 = 1e-8;

fn assert_orthogonal_to_constraint_block(
    design: &DesignMatrix,
    constraint: ArrayView2<'_, f64>,
    termname: &str,
) -> Result<(), BasisError> {
    let rel = orthogonality_relative_residual_for_design(design, constraint)?;
    if rel > ORTHOGONALITY_REL_RESIDUAL_TOL {
        return Err(BasisError::CollectionGaugeNotOrthogonal {
            term: termname.to_string(),
            residual: rel,
            tolerance: ORTHOGONALITY_REL_RESIDUAL_TOL,
        });
    }
    Ok(())
}

/// `X − C·R`: a matrix where `X` is held as one. Elsewhere it is one coefficient transform of a
/// [`gam_linalg::matrix::BlockDesignOperator`] of both, so that a lazy design stays lazy.
fn subtract_row_space_correction(
    design: DesignMatrix,
    constraint: ArrayView2<'_, f64>,
    correction: ArrayView2<'_, f64>,
    termname: &str,
) -> Result<DesignMatrix, BasisError> {
    use gam_linalg::matrix::{BlockDesignOperator, DesignBlock};
    let p = design.ncols();
    let q = constraint.ncols();
    let k = correction.ncols();
    if correction.nrows() != q || p != k {
        return Err(BasisError::InvalidInput(format!(
            "row-space correction shape mismatch for term '{termname}': design is {}x{p}, \
             constraint is {}x{q}, correction is {}x{k}",
            design.nrows(),
            constraint.nrows(),
            correction.nrows(),
        )));
    }
    if q == 0 {
        return Ok(design);
    }
    if let DesignMatrix::Dense(held) = &design
        && let Some(difference) = held.minus_product(constraint, correction)
    {
        return Ok(DesignMatrix::Dense(difference));
    }
    let design_block = match design {
        DesignMatrix::Dense(inner) => DesignBlock::Dense(inner),
        DesignMatrix::Sparse(inner) => DesignBlock::Sparse(inner),
    };
    let stacked = BlockDesignOperator::new(vec![
        design_block,
        DesignBlock::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            constraint.to_owned(),
        )),
    ])
    .map_err(BasisError::InvalidInput)?;
    // `[I ; −R]`: the identity on the design's own columns, the negated
    // correction on the constraint's.
    let mut transform = Array2::<f64>::zeros((p + q, k));
    for i in 0..p {
        transform[[i, i]] = 1.0;
    }
    for i in 0..q {
        for j in 0..k {
            transform[[p + i, j]] = -correction[[i, j]];
        }
    }
    let operator = gam_linalg::matrix::CoefficientTransformOperator::new(
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(stacked)),
        transform,
    )
    .map_err(|e| {
        BasisError::InvalidInput(format!(
            "row-space correction failed for term '{termname}': {e}"
        ))
    })?;
    Ok(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(operator)),
    ))
}

/// `D = X − C·R` with `CᵀD = 0`, and `R`.
fn orthogonal_rest(
    design: DesignMatrix,
    constraint: ArrayView2<'_, f64>,
    termname: &str,
) -> Result<(DesignMatrix, Array2<f64>), BasisError> {
    let correction = FixedRowSpaceProjector::from_constraint_block(constraint)?
        .row_space_correction(&design)?;
    let rest = subtract_row_space_correction(design, constraint, correction.view(), termname)?;
    assert_orthogonal_to_constraint_block(&rest, constraint, termname)?;
    Ok((rest, correction))
}

/// Write the rows of `design` into `target`.
fn copy_design(
    design: &DesignMatrix,
    mut target: ndarray::ArrayViewMut2<'_, f64>,
) -> Result<(), BasisError> {
    const CHUNK: usize = 1024;
    let n = design.nrows();
    for first in (0..n).step_by(CHUNK) {
        let rows = first..(first + CHUNK).min(n);
        let chunk = design
            .try_row_chunk(rows.clone())
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        target.slice_mut(s![rows, ..]).assign(&chunk);
    }
    Ok(())
}

/// `C` on the given rows: the parametric block if it leads, then the blocks of the owners.
fn build_constraint_block(
    data: ArrayView2<'_, f64>,
    linear_terms: &[LinearTermSpec],
    termspec: &SmoothTermSpec,
    has_parametric_block: bool,
    owner_blocks: &[&DesignMatrix],
) -> Result<Array2<f64>, BasisError> {
    let n = data.nrows();
    let parametric = if has_parametric_block {
        build_parametric_constraint_block_for_term(data, linear_terms, termspec)?
    } else {
        Array2::zeros((n, 0))
    };
    let mut start = parametric.ncols();
    let width = start + owner_blocks.iter().map(|owner| owner.ncols()).sum::<usize>();
    let mut block = Array2::<f64>::zeros((n, width));
    block.slice_mut(s![.., ..start]).assign(&parametric);
    for owner in owner_blocks {
        let end = start + owner.ncols();
        copy_design(owner, block.slice_mut(s![.., start..end]))?;
        start = end;
    }
    Ok(block)
}

fn design_cross_relative_residual(
    lhs: &DesignMatrix,
    rhs: &DesignMatrix,
) -> Result<f64, BasisError> {
    let n = lhs.nrows();
    if rhs.nrows() != n {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: n,
            constraintrows: rhs.nrows(),
        });
    }
    const CHUNK: usize = 1024;
    let mut cross = Array2::<f64>::zeros((lhs.ncols(), rhs.ncols()));
    let mut lhs_sumsq = 0.0;
    let mut rhs_sumsq = 0.0;
    for start in (0..n).step_by(CHUNK) {
        let end = (start + CHUNK).min(n);
        let lhs_chunk = lhs
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        let rhs_chunk = rhs
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        cross += &gam_linalg::faer_ndarray::fast_atb(&lhs_chunk, &rhs_chunk);
        lhs_sumsq += lhs_chunk.iter().map(|v| v * v).sum::<f64>();
        rhs_sumsq += rhs_chunk.iter().map(|v| v * v).sum::<f64>();
    }
    let num = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
    let denom = lhs_sumsq.sqrt() * rhs_sumsq.sqrt();
    // A block with no mass overlaps nothing; say so instead of dividing by a
    // floored zero.
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok(num / denom)
}

/// The products of a smooth's own variables that linear terms have, each once: `x` and `x:z` beside
/// `s(x, z)`. After the intercept they are the constraint block `[1 | products]`, and the smooth
/// gives them up. It keeps all other directions of its null space: beside `s(x)` the term `x:z`
/// takes nothing, as it is no function of `x`.
///
/// `x:g` with a factor `g` has a slope for every level unless `x` is a term too, so its columns
/// together have `x`. A random curve gives up nothing ([`SmoothBasisSpec::is_random_curve`]).
///
/// The derivative of the design has the products in this order as well.
pub(super) fn parametric_products(
    linear_terms: &[LinearTermSpec],
    termspec: &SmoothTermSpec,
) -> Vec<Vec<usize>> {
    if termspec.basis.is_random_curve() {
        return Vec::new();
    }
    let feature_cols = smooth_term_feature_cols(termspec);
    let mut products = Vec::new();
    for linear in linear_terms {
        let mut cols = linear.feature_cols.clone();
        cols.sort_unstable();
        if !cols.is_empty()
            && cols.iter().all(|col| feature_cols.contains(col))
            && !products.contains(&cols)
        {
            products.push(cols);
        }
    }
    products
}

/// `(by_col, value_bits)` of the level whose rows this smooth is for, when it is one of those that
/// `s(x, by=fac)` becomes. `None` for all others.
///
/// Such a smooth contains the constant on the rows of its level, which is a column of the factor's
/// own effect. Centered on all rows it would keep that constant, and penalty and ridge would share
/// each level's height between the two: a Weibull model by factor had wrong offsets for its groups
/// (#900). So it is centered on its own rows, and gives up the line `x·1_g` too for the axes of
/// [`factor_by_level_slope_axes`].
///
/// Also `None` for random curves in each level. Their mean belongs to them
/// ([`SmoothBasisSpec::is_random_curve`]), and the effect of the level must not take it.
pub(super) fn factor_by_level_gate(termspec: &SmoothTermSpec) -> Option<(usize, u64)> {
    match &termspec.basis {
        SmoothBasisSpec::ByVariable {
            by_col,
            by: ByVariableSpec::Level { value_bits, .. },
            ..
        } if !termspec.basis.is_random_curve() => Some((*by_col, *value_bits)),
        _ => None,
    }
}

/// One on the rows of the level a [`factor_by_level_gate`] term is for and zero on the others.
fn factor_by_level_indicator(
    data: ArrayView2<'_, f64>,
    termspec: &SmoothTermSpec,
) -> Result<Option<Array1<f64>>, BasisError> {
    match &termspec.basis {
        SmoothBasisSpec::ByVariable {
            by_col,
            by: by @ ByVariableSpec::Level { .. },
            ..
        } => Ok(Some(column_product(data, &[*by_col])?.mapv_into(|value| by.factor(value)))),
        _ => Ok(None),
    }
}

/// The axes on which the smooth of one factor level leaves its line `x·1_g` to the interaction
/// `x:g`. Both of these have to hold:
/// * The penalty leaves the line in `x` free: an open B-spline in `x` of degree 1 or more with a
///   roughness of order 2 or more and free ends, or a thin plate with `x` among its axes and not
///   periodic there.
/// * `x` is a linear term of the model, so the slope that all levels share is in it.
///
/// A smooth with a shape constraint leaves nothing. The term builder, which adds `x:g`, and the
/// constraint block both ask here.
pub(crate) fn factor_by_level_slope_axes(
    linear_terms: &[LinearTermSpec],
    termspec: &SmoothTermSpec,
) -> Vec<usize> {
    let SmoothBasisSpec::ByVariable {
        inner,
        by: ByVariableSpec::Level { .. },
        ..
    } = &termspec.basis
    else {
        return Vec::new();
    };
    if !termspec.shape.is_none() {
        return Vec::new();
    }
    let null_axes: Vec<usize> = match inner.as_ref() {
        SmoothBasisSpec::BSpline1D { feature_col, spec }
            if spec.degree >= 1
                && spec.penalty_order >= 2
                && !matches!(spec.knotspec, BSplineKnotSpec::PeriodicUniform { .. })
                && spec.boundary_conditions == BSplineBoundaryConditions::default() =>
        {
            vec![*feature_col]
        }
        SmoothBasisSpec::ThinPlate {
            feature_cols, spec, ..
        } => feature_cols
            .iter()
            .enumerate()
            .filter(|(k, _)| {
                spec.periodic
                    .as_ref()
                    .is_none_or(|periods| periods.get(*k).is_none_or(Option::is_none))
            })
            .map(|(_, &axis)| axis)
            .collect(),
        _ => Vec::new(),
    };
    null_axes
        .into_iter()
        .filter(|&axis| {
            linear_terms.iter().any(|linear| linear.feature_cols == [axis])
        })
        .collect()
}

fn build_parametric_constraint_block_for_term(
    data: ArrayView2<'_, f64>,
    linear_terms: &[LinearTermSpec],
    termspec: &SmoothTermSpec,
) -> Result<Array2<f64>, BasisError> {
    let n = data.nrows();

    // The constant on the rows of its level belongs to the factor's effect, and `x·1_g` to the
    // interaction `x:g`.
    if let Some(indicator) = factor_by_level_indicator(data, termspec)? {
        let slope_axes = factor_by_level_slope_axes(linear_terms, termspec);
        let mut c = Array2::<f64>::zeros((n, 1 + slope_axes.len()));
        for (j, &axis) in slope_axes.iter().enumerate() {
            c.column_mut(j + 1).assign(&(column_product(data, &[axis])? * &indicator));
        }
        c.column_mut(0).assign(&indicator);
        return Ok(c);
    }

    let products = parametric_products(linear_terms, termspec);
    let mut c = Array2::<f64>::ones((n, 1 + products.len()));
    for (j, cols) in products.iter().enumerate() {
        c.column_mut(j + 1).assign(&column_product(data, cols)?);
    }
    Ok(c)
}

/// `X·T` stored sparse, when so many rows of `X` are empty that the product
/// stays below the density of a sparse term collection: a smooth gated to one
/// level of a factor.
fn row_sparse_product(
    x: &SparseColMat<usize, f64>,
    transform: &Array2<f64>,
) -> Option<DesignMatrix> {
    let (symbolic, entries) = x.parts();
    let mut place = vec![usize::MAX; x.nrows()];
    for &row in symbolic.row_idx() {
        place[row] = 0;
    }
    let mut rows = Vec::new();
    for (row, place) in place.iter_mut().enumerate() {
        if *place == 0 {
            *place = rows.len();
            rows.push(row);
        }
    }
    if rows.len() as f64 > BLOCK_SPARSE_MAX_DENSITY * x.nrows() as f64 {
        return None;
    }
    let mut occupied = Array2::<f64>::zeros((rows.len(), x.ncols()));
    for (column, mut values) in occupied.columns_mut().into_iter().enumerate() {
        for entry in symbolic.col_ptr()[column]..symbolic.col_ptr()[column + 1] {
            values[place[symbolic.row_idx()[entry]]] = entries[entry];
        }
    }
    let product = fast_ab(&occupied, transform);
    Some(sparse_columns(
        x.nrows(),
        product.ncols(),
        (0..=product.ncols()).map(|column| column * rows.len()).collect(),
        rows.repeat(product.ncols()),
        product.t().iter().copied().collect(),
    ))
}

/// `X·T` for a term's design. It stays an operator over `X`, whose cross-product
/// is `Tᵀ(XᵀWX)T`: no dense copy of a sparse `X` or of `X·T` is made.
pub fn apply_smooth_transform_to_design(
    design_local: DesignMatrix,
    transform: &Array2<f64>,
    termname: &str,
) -> Result<DesignMatrix, BasisError> {
    if let Some(product) = design_local
        .as_sparse()
        .and_then(|sparse| row_sparse_product(sparse, transform))
    {
        return Ok(product);
    }
    crate::basis::lazy_charted_design(design_local, transform).map_err(|e| {
        BasisError::InvalidInput(format!(
            "smooth identifiability transform failed for term '{termname}': {e}"
        ))
    })
}

fn design_frobenius_norm(design: &DesignMatrix) -> Result<f64, BasisError> {
    let n = design.nrows();
    const CHUNK: usize = 1024;
    let mut sumsq = 0.0;
    for start in (0..n).step_by(CHUNK) {
        let end = (start + CHUNK).min(n);
        let chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        sumsq += chunk.iter().map(|v| v * v).sum::<f64>();
    }
    Ok(sumsq.sqrt())
}

/// A term's penalties in the coordinates of its collection, for its build and for each rebuild in a
/// search. Its null-space ridges are not yet those of the functions that are free there.
fn penalty_candidates_under_collection_gauge(
    active_penalties: &[ActivePenalty],
    gauge: &gam_problem::Gauge,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    active_penalties
        .par_iter()
        .map(|penalty| -> Result<PenaltyCandidate, BasisError> {
            let (matrix, scale) = penalty
                .quadratic("smooth penalty")?
                .restricted(gauge, "restricted smooth penalty")?
                .normalized();
            Ok(PenaltyCandidate {
                matrix,
                source: penalty.info.source.clone(),
                normalization_scale: penalty.info.normalization_scale * scale,
            })
        })
        .collect()
}

/// Whether a smooth's design on the data rows must be made orthogonal to the intercept and
/// the products other terms carry.
///
/// A kernel smooth is constrained in its coefficients at the centers, which leaves a nearly
/// constant part on the rows for the intercept to fight over (#531, #532). B-spline and
/// tensor bases are centered on the rows when they are built, harmonics start at degree one,
/// and PCA scores are centred on the rows unless asked not to be. Only the polynomial null spaces
/// contain the constant exactly, so whether the direction is deleted or projected out is
/// decided from the design (#2747).
fn smooth_requires_parametric_orthogonality(basis: &SmoothBasisSpec) -> bool {
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => {
            smooth_requires_parametric_orthogonality(inner)
        }
        SmoothBasisSpec::ThinPlate { spec, .. } => {
            matches!(spec.identifiability, SpatialIdentifiability::OrthogonalToParametric)
        }
        SmoothBasisSpec::Duchon { spec, .. } => {
            matches!(spec.identifiability, SpatialIdentifiability::OrthogonalToParametric)
        }
        SmoothBasisSpec::Matern { spec, .. } => matches!(
            spec.identifiability,
            MaternIdentifiability::CenterSumToZero | MaternIdentifiability::CenterLinearOrthogonal
        ),
        SmoothBasisSpec::Sphere { spec, .. } => {
            matches!(spec.method, crate::basis::SphereMethod::Wahba)
                && matches!(spec.identifiability, SphericalSplineIdentifiability::CenterSumToZero)
        }
        SmoothBasisSpec::ConstantCurvature { spec, .. } => {
            matches!(spec.identifiability, ConstantCurvatureIdentifiability::CenterSumToZero)
        }
        SmoothBasisSpec::BSpline1D { .. }
        | SmoothBasisSpec::TensorBSpline { .. }
        | SmoothBasisSpec::Pca { .. }
        | SmoothBasisSpec::FactorSmooth { .. } => false,
    }
}

/// `metadata` with `transform` after the chart that it has. A kind without a chart stays as it is:
/// that of a factor smooth describes the curve of one level. The placed term keeps `T` for every
/// kind, and a replay reads it there.
fn with_identifiability_transform(
    mut metadata: BasisMetadata,
    transform: Option<&Array2<f64>>,
) -> Result<BasisMetadata, BasisError> {
    let Some(transform) = transform else {
        return Ok(metadata);
    };
    refuse_chart_without_place(&metadata)?;
    if let Some(slot) = chart_slot(&mut metadata) {
        let composed = match slot.as_ref() {
            Some(chart) if chart.ncols() != transform.nrows() => {
                gam_problem::bail_dim_basis!(
                    "identifiability transform mismatch: the chart is {}x{}, the transform {}x{}",
                    chart.nrows(),
                    chart.ncols(),
                    transform.nrows(),
                    transform.ncols(),
                )
            }
            Some(chart) => chart.dot(transform),
            None => transform.clone(),
        };
        *slot = Some(composed);
    }
    Ok(metadata)
}

/// `metadata` with `transform` in place of its chart.
///
/// The freeze of a placed term saves the term's own chart and not the composition in the
/// metadata, because a replay applies the two one after another, as the fit does (#3001).
pub(crate) fn with_replaced_identifiability_transform(
    metadata: &BasisMetadata,
    transform: Option<&Array2<f64>>,
) -> Result<BasisMetadata, BasisError> {
    if transform.is_some() {
        refuse_chart_without_place(metadata)?;
    }
    let mut metadata = metadata.clone();
    if let Some(slot) = chart_slot(&mut metadata) {
        *slot = transform.cloned();
    }
    Ok(metadata)
}

/// Where a basis keeps its chart. A kind without one is listed, so a new kind has to answer.
pub(super) fn chart_slot(metadata: &mut BasisMetadata) -> Option<&mut Option<Array2<f64>>> {
    match metadata {
        BasisMetadata::Curve { identifiability_transform: chart, .. }
        | BasisMetadata::ThinPlate { identifiability_transform: chart, .. }
        | BasisMetadata::Matern { identifiability_transform: chart, .. }
        | BasisMetadata::Duchon { identifiability_transform: chart, .. }
        | BasisMetadata::TensorBSpline { identifiability_transform: chart, .. }
        | BasisMetadata::Sphere { constraint_transform: chart, .. }
        | BasisMetadata::ConstantCurvature { constraint_transform: chart, .. } => Some(chart),
        BasisMetadata::FactorSmooth { .. } | BasisMetadata::Pca { .. } => None,
    }
}

/// Refuses a chart on the columns of a Matérn smooth with a constant of its own.
///
/// Its chart `Z` acts on the kernel columns `K` alone, and the constant follows it: `[K·Z | 1]`.
/// A chart on those columns composes with `Z` only when no constant is appended. Otherwise the
/// composition fails on its shape, or fits the shape of `Z` by accident and is taken for it,
/// with a penalty one column wider than the design (#3632). A term with `identifiability=none`
/// shares nothing with other terms and gets no chart.
fn refuse_chart_without_place(metadata: &BasisMetadata) -> Result<(), BasisError> {
    if let BasisMetadata::Matern { include_intercept: true, .. } = metadata {
        crate::bail_invalid_basis!(
            "matern include_intercept=true appends a constant column after the kernel \
             chart, but this term collection transforms the term's realized columns to \
             center the term against the model's constant. The Matérn chart acts on the \
             kernel columns alone, so it cannot carry that transform. The model's \
             intercept already spans the constant; drop include_intercept=true"
        );
    }
    Ok(())
}

// `pub` so the #1601-orphaned design-assembly constraint regression guards
// (re-homed into gam-models) can assert the realized constraint orthogonality
// residual directly against this exact production helper rather than a copy.
pub fn orthogonality_relative_residual_for_design(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
) -> Result<f64, BasisError> {
    const CHUNK: usize = 1024;
    let n = design.nrows();
    if constraint_matrix.nrows() != n {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: n,
            constraintrows: constraint_matrix.nrows(),
        });
    }
    // Both sums from one pass: an operator makes its rows anew each time they are read.
    let mut cross = Array2::<f64>::zeros((design.ncols(), constraint_matrix.ncols()));
    let mut sum_of_squares = 0.0;
    for start in (0..n).step_by(CHUNK) {
        let rows = start..(start + CHUNK).min(n);
        let chunk = design
            .try_row_chunk(rows.clone())
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        cross += &gam_linalg::faer_ndarray::fast_atb(&chunk, &constraint_matrix.slice(s![rows, ..]));
        sum_of_squares += chunk.iter().map(|v| v * v).sum::<f64>();
    }
    let num = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
    let c_norm = constraint_matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let denom = sum_of_squares.sqrt() * c_norm;
    // An empty design or an empty constraint has no overlap to measure.
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok(num / denom)
}

#[cfg(test)]
mod gauged_ridge_tests {
    use super::*;
    use ndarray::array;

    /// Two curvature penalties and a ridge `AᵀA` beside them, as `bs="sz"` has for its levels.
    /// Without a gauge the ridge stays what it is. The gauge `Z` leaves only `e₂` free of both
    /// curvatures. There `AZe₂ = (1, 1)`, and what the ridge charges is `|(1, 1)·AZγ|²/2`. Another
    /// choice `ZQ` of the coordinates gives the same penalty of the same functions.
    #[test]
    fn a_ridge_of_curves_does_not_depend_on_the_coordinates() {
        let whole = Array2::<f64>::eye(4);
        let z = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]];
        let q = array![[1.0, 0.0, 0.5], [0.4, 2.0, -1.0], [0.3, 0.0, 3.0]];
        let half = 0.5_f64.sqrt();
        let root = array![[half, 2.0 * half, half]];
        let kept = array![[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        for (gauge, root) in [(whole, kept), (z.clone(), root.clone()), (z.dot(&q), root.dot(&q))] {
            let ridge = ridge_in_gauge(gauge);
            for (got, want) in ridge.iter().zip(&root.t().dot(&root)) {
                assert!((got - want).abs() < 1e-12, "{ridge:?}");
            }
        }
    }

    fn ridge_in_gauge(gauge: Array2<f64>) -> Array2<f64> {
        let candidates = [
            (array![1.0, 0.0, 0.0, 0.0], PenaltySource::Primary),
            (array![0.0, 0.0, 1.0, 0.0], PenaltySource::Primary),
            (array![0.0, 1.0, 0.0, 1.0], PenaltySource::DoublePenaltyNullspace),
        ]
        .into_iter()
        .map(|(diagonal, source)| PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(Array2::from_diag(&diagonal), "test")
                .expect("a diagonal penalty"),
            source,
            normalization_scale: 1.0,
        })
        .collect();
        let active = filter_penalty_candidates(candidates).expect("three penalties").active;
        let gauge = gam_problem::Gauge::from_block_transforms(&[gauge]);
        let mut gauged = penalty_candidates_under_collection_gauge(&active, &gauge)
            .expect("the gauge restricts them");
        crate::basis::project_null_ridges(&mut gauged).expect("the ridge of the free functions");
        gauged[2].matrix.dense() * gauged[2].normalization_scale
    }
}

#[cfg(test)]
mod sparse_transform_tests {
    use super::*;
    use faer::sparse::{SparseColMat, Triplet};
    use gam_linalg::matrix::{LinearOperator, SparseDesignMatrix};
    use ndarray::{Array1, Array2, array};

    /// A 7×5 design with two nonzeros per row, the local-support shape of a
    /// B-spline Khatri-Rao design, returned with its dense copy for the oracle.
    fn two_per_row_sparse() -> (SparseColMat<usize, f64>, Array2<f64>) {
        let (n, p) = (7usize, 5usize);
        let mut dense = Array2::<f64>::zeros((n, p));
        let mut triplets = Vec::new();
        for i in 0..n {
            for (offset, value) in [(0usize, 1.0 + i as f64 * 0.25), (1usize, -0.5 + i as f64 * 0.125)] {
                let j = (i + offset) % p;
                dense[[i, j]] = value;
                triplets.push(Triplet::new(i, j, value));
            }
        }
        let sparse = SparseColMat::try_new_from_triplets(n, p, &triplets).expect("sparse design");
        (sparse, dense)
    }

    /// The collection's chart on a sparse design must stay an operator over the
    /// sparse inner: no materialized `X` and no cached `X · T`, before or after
    /// the matvec and cross-product a solver calls, while agreeing with the dense
    /// `X · T` to rounding.
    #[test]
    fn a_sparse_design_takes_its_coefficient_transform_by_operator_without_a_dense_copy() {
        let (sparse, dense) = two_per_row_sparse();
        let transform = array![
            [1.0, 0.5, 0.0, -0.25],
            [0.0, 1.0, 0.75, 0.0],
            [-0.5, 0.0, 1.0, 0.5],
            [0.25, -0.75, 0.0, 1.0],
            [0.0, 0.25, -0.5, 0.75]
        ];
        let design = apply_smooth_transform_to_design(
            DesignMatrix::Sparse(SparseDesignMatrix::new(sparse)),
            &transform,
            "sparse_probe",
        )
        .expect("transform a sparse design");
        let expected = dense.dot(&transform);
        let DesignMatrix::Dense(lazy) = &design else {
            panic!("a transformed sparse design is the dense-shaped operator X · T; got {design:?}");
        };
        assert!(
            !lazy.is_materialized_dense(),
            "the transformed sparse design must be operator-backed, not a materialized n×p copy"
        );

        let beta = array![0.5, -1.0, 2.0, 0.25];
        let got = design.apply(&beta);
        let want = expected.dot(&beta);
        for (got_i, want_i) in got.iter().zip(want.iter()) {
            assert!(
                (got_i - want_i).abs() <= 1e-13 * (1.0 + want_i.abs()),
                "X·T·β: operator {got_i} against dense {want_i}"
            );
        }
        let weights = Array1::from_shape_fn(dense.nrows(), |i| 0.5 + i as f64 * 0.1);
        let got_xtwx = design.diag_xtw_x(&weights).expect("XᵀWX through the operator");
        let want_xtwx = expected.t().dot(&Array2::from_diag(&weights)).dot(&expected);
        for ((r, c), want_rc) in want_xtwx.indexed_iter() {
            assert!(
                (got_xtwx[[r, c]] - want_rc).abs() <= 1e-12 * (1.0 + want_rc.abs()),
                "(X·T)ᵀW(X·T)[{r},{c}]: operator {} against dense {want_rc}",
                got_xtwx[[r, c]]
            );
        }
        assert!(
            lazy.as_dense_ref().is_none(),
            "after X·β and XᵀWX the sparse inner must still carry no dense X · T copy"
        );
    }

    /// The inner the operator wraps is the Khatri-Rao tensor design itself: a cubic ⊗
    /// cubic `te(x, h)` with no identifiability chart stores at most
    /// ∏(degree + 1) = 16 nonzeros per row.
    #[test]
    fn a_cubic_te_design_stores_at_most_sixteen_nonzeros_per_row() {
        let n = 400usize;
        let data = Array2::from_shape_fn((n, 2), |(i, j)| {
            let phi = [0.6180339887498949_f64, 0.7548776662466927][j];
            ((i as f64 + 0.5) * phi).fract()
        });
        let marginal = |num_internal_knots: usize| crate::basis::BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: crate::basis::BSplineKnotSpec::Generate {
                data_range: (0.0, 1.0),
                num_internal_knots,
            },
            double_penalty: false,
            identifiability: crate::basis::BSplineIdentifiability::None,
            boundary_conditions: Default::default(),
        };
        let spec = crate::smooth::TensorBSplineSpec {
            marginalspecs: vec![marginal(6), marginal(5)],
            double_penalty: false,
            identifiability: crate::smooth::TensorBSplineIdentifiability::None,
            penalty_decomposition: Default::default(),
            adaptive: false,
        };
        let built = crate::smooth::build_tensor_bspline_basis(data.view(), &[0, 1], &spec, true)
            .expect("te(x, h) basis");
        let DesignMatrix::Sparse(sparse) = &built.design else {
            panic!("te(x, h) with no identifiability chart must build the sparse Khatri-Rao design; got {:?}", built.design);
        };
        let csc: &SparseColMat<usize, f64> = sparse.as_ref();
        let mut per_row = vec![0usize; n];
        for &row in csc.symbolic().row_idx() {
            per_row[row] += 1;
        }
        let widest = per_row.iter().copied().max().unwrap_or(0);
        assert!(
            widest <= 16 && per_row.iter().all(|&count| count > 0),
            "every row of the cubic ⊗ cubic Khatri-Rao design must store between 1 and 16 nonzeros; widest row stores {widest}"
        );
    }
}

#[cfg(test)]
mod frozen_linear_term_mass_rebuild_tests {
    use super::*;

    /// The design takes `n·p` numbers, and two columns beside it are allowed: the one being made
    /// and one that the allocator keeps. Two designs were needed once.
    ///
    /// `VmHWM` is the largest size of the whole process, in which other tests run at the same time
    /// (#2958). So the build is measured in a process of its own that runs this test alone. A
    /// `--skip` that fits no test tells it so.
    #[cfg(target_os = "linux")]
    #[test]
    fn million_row_linear_design_stays_below_derived_peak_rss() {
        const CHILD_ROLE: &str = "__gam_terms_isolated_design_rss_child";
        const REPORT: &str = "isolated peak RSS growth";
        if std::env::args().any(|argument| argument == CHILD_ROLE) {
            fn hwm() -> usize {
                std::fs::read_to_string("/proc/self/status")
                    .expect("Linux status")
                    .lines()
                    .find_map(|line| line.strip_prefix("VmHWM:")?.split_whitespace().next()?.parse::<usize>().ok())
                    .expect("VmHWM") * 1024
            }
            let (n, p) = (1_000_000usize, 16usize);
            let data = Array2::from_shape_fn((n, p), |(i, j)| ((i + j) % 19) as f64);
            let spec = TermCollectionSpec {
                linear_terms: (0..p).map(|j| LinearTermSpec {
                    name: format!("x{j}"), feature_cols: vec![j],
                    double_penalty: false,
                    coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
                    coefficient_min: None, coefficient_max: None, frozen_function_mass: None,
                }).collect(),
                random_effect_terms: vec![], smooth_terms: vec![],
                level: Default::default(),
            };
            let before = hwm();
            let built = build_term_collection_design(data.view(), &spec).expect("million-row design");
            let growth = hwm().saturating_sub(before);
            let column_bytes = n * std::mem::size_of::<f64>();
            let derived_limit = n * p * std::mem::size_of::<f64>() + 2 * column_bytes;
            assert!(growth <= derived_limit, "peak RSS growth {growth} exceeded derived {derived_limit}");
            assert_eq!(built.design.nrows(), n);
            println!("{REPORT} {growth} within derived {derived_limit}");
            return;
        }
        let test_name = format!(
            "{}::million_row_linear_design_stays_below_derived_peak_rss",
            module_path!().split_once("::").expect("a crate-qualified module path").1
        );
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", &test_name, "--test-threads=1", "--nocapture", "--skip", CHILD_ROLE])
            .output()
            .expect("run the isolated design-build child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("running 1 test") && stdout.contains(REPORT),
            "the isolated design-build child must run this test alone and report its growth; \
             status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
    }

    /// One `double_penalty=true` linear term named `x`, no smooth/random-effect
    /// terms — the minimal spec that exercises `linear_function_mass` without
    /// dragging in basis construction.
    fn one_linear_term_spec() -> TermCollectionSpec {
        TermCollectionSpec {
            linear_terms: vec![LinearTermSpec {
                name: "x".to_string(),
                feature_cols: vec![0],
                double_penalty: true,
                coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
                coefficient_min: None,
                coefficient_max: None,
                frozen_function_mass: None,
            }],
            random_effect_terms: Vec::new(),
            smooth_terms: Vec::new(),
            level: Default::default(),
        }
    }

    fn training_data_varying_x(n: usize) -> Array2<f64> {
        let mut data = Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            // Genuinely varying, well away from zero for every row.
            data[[i, 0]] = 1.0 + i as f64;
        }
        data
    }

    fn constant_zero_x(n_rows: usize) -> Array2<f64> {
        Array2::<f64>::zeros((n_rows, 1))
    }

    /// A column that is 0 on all rows of a fit is an error.
    #[test]
    fn unfrozen_spec_still_rejects_a_genuinely_zero_training_column() {
        let spec = one_linear_term_spec();
        let degenerate_training_data = constant_zero_x(20);
        let err = build_term_collection_design(degenerate_training_data.view(), &spec)
            .expect_err("an unfrozen spec fit directly on an all-zero column must still fail");
        let message = err.to_string();
        assert!(
            message.contains("identically zero"),
            "expected the identifiability guard's message, got: {message}"
        );
    }

    /// A design made on rows where a covariate is constant takes the mass of the fitted rows, and
    /// does not call the column zero (#1561).
    #[test]
    fn frozen_spec_rebuilds_at_a_constant_evaluation_column_using_the_training_mass() {
        let spec = one_linear_term_spec();
        let training_data = training_data_varying_x(40);

        let training_design = build_term_collection_design(training_data.view(), &spec)
            .expect("fit-time build over a genuinely varying column must succeed");
        let training_mass = training_design
            .linear_function_masses
            .first()
            .copied()
            .flatten()
            .expect("a double_penalty=true term must report its fit-time function mass");
        assert!(
            training_mass > 0.0,
            "training mass for a genuinely varying column must be strictly positive, got {training_mass}"
        );

        let frozen_spec = freeze_term_collection_from_design(&spec, &training_design)
            .expect("freezing the spec against its own fit-time design must succeed");
        assert_eq!(
            frozen_spec.linear_terms[0].frozen_function_mass,
            Some(training_mass),
            "freezing must persist the exact fit-time mass onto the term"
        );

        // The rebuild-time evaluation grid: `x` is constant (zero) across
        // every one of these rows, exactly like an anchor/group-anchor probe
        // that fixes a covariate to isolate another effect.
        let evaluation_grid = constant_zero_x(3);
        let rebuilt_design = build_term_collection_design(evaluation_grid.view(), &frozen_spec)
            .expect(
                "rebuilding a FROZEN spec's design at a constant-covariate evaluation grid must \
                 succeed — the training-time mass is reused, never recomputed from these rows",
            );
        assert_eq!(
            rebuilt_design
                .linear_function_masses
                .first()
                .copied()
                .flatten(),
            Some(training_mass),
            "the rebuilt design must carry the REUSED training-time mass, not a value \
             recomputed from the (all-zero) evaluation rows"
        );
    }
}

#[cfg(test)]
mod random_effect_penalty_index_tests {
    use super::*;

    fn linear(
        name: &str,
        col: usize,
        double_penalty: bool,
        geometry: LinearCoefficientGeometry,
    ) -> LinearTermSpec {
        LinearTermSpec {
            name: name.to_string(),
            feature_cols: vec![col],
            double_penalty,
            coefficient_geometry: geometry,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }
    }

    fn group(name: &str, col: usize) -> RandomEffectTermSpec {
        RandomEffectTermSpec::of_factor(name, col, true)
    }

    /// Two slopes with a ridge, one without and one with bounds stand before the random effects.
    /// The index once counted one of them, and an unknown level of a random effect was predicted
    /// with the λ of a slope.
    #[test]
    fn random_effect_penalty_index_names_the_emitted_random_effect_ridge() {
        let n = 24;
        let data = Array2::from_shape_fn((n, 6), |(i, j)| match j {
            0 => 1.0 + i as f64,
            1 => ((i * 7) % 11) as f64 - 5.0,
            2 => (i % 5) as f64,
            3 => ((i * 3) % 13) as f64 / 13.0,
            4 => (i % 3) as f64,
            _ => (i % 4) as f64,
        });
        let shrink = LinearCoefficientGeometry::Bounded {
            min: -1.0,
            max: 1.0,
            prior: BoundedCoefficientPriorSpec::Shrinkage,
        };
        let spec = TermCollectionSpec {
            linear_terms: vec![
                linear("x0", 0, true, LinearCoefficientGeometry::Unconstrained),
                linear("x1", 1, true, LinearCoefficientGeometry::Unconstrained),
                linear("x2", 2, false, LinearCoefficientGeometry::Unconstrained),
                linear("x3", 3, false, shrink),
            ],
            random_effect_terms: vec![group("g0", 4), group("g1", 5)],
            smooth_terms: Vec::new(),
            level: Default::default(),
        };
        let design = build_term_collection_design(data.view(), &spec).expect("design builds");
        for (term_idx, term) in spec.random_effect_terms.iter().enumerate() {
            let index = spec.random_effect_penalty_index(term_idx);
            assert_eq!(index, 3 + term_idx);
            let info = design
                .penaltyinfo
                .get(index)
                .unwrap_or_else(|| panic!("no penalty block at index {index}"));
            assert!(
                matches!(
                    &info.penalty.source,
                    crate::basis::PenaltySource::Other(source)
                        if *source == format!("RandomEffectRidge({})", term.name)
                ),
                "penalty block {index} is {:?}, not the ridge of '{}'",
                info.penalty.source,
                term.name
            );
        }
    }
}
