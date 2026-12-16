use super::*;

// ---------------------------------------------------------------------------
// Warm start
// ---------------------------------------------------------------------------

/// Compute initial β so that the SCOP-CTN model starts with a positive
/// derivative and approximately centered transformed response.
///
/// Direct-alpha SCOP is affine in the shape rows:
/// `h'=Σ M_k(y)α_k(x)`. The warm start gives every shape row the same
/// covariate vector, scaled to match the weighted average derivative target,
/// and then solves only the location row `b(x)` against the remaining affine
/// target. That vector has to put `α_k` inside the monotonicity cone at every
/// covariate row, not on average (gam#4567).
pub(crate) fn compute_warm_start(
    basis: &ResponseBasis,
    weights: &Array1<f64>,
    offset: &Array1<f64>,
    covariate_design: &DesignMatrix,
    covariate_penalties: &[PenaltyMatrix],
) -> Result<Array1<f64>, String> {
    let response = &basis.response;
    let (p_resp, p_cov) = (basis.p_resp(), covariate_design.ncols());
    let n = response.len();
    let p_total = p_resp * p_cov;
    if p_resp < 2 {
        return Err(TransformationNormalError::InvalidInput {
            reason: format!(
                "transformation warm start requires at least 2 response basis columns, got {p_resp}"
            ),
        }
        .into());
    }

    let ws = estimate_default_warm_start(response, weights, covariate_design, covariate_penalties)?;
    if ws.location.len() != n || ws.scale.len() != n {
        return Err(TransformationNormalError::InvalidInput {
            reason: "warm start location/scale length mismatch".to_string(),
        }
        .into());
    }

    // Per-row affine targets for the transformation scale.
    let mut target_h = Array1::<f64>::zeros(n);
    let mut target_hp = Array1::<f64>::zeros(n);
    for i in 0..n {
        let tau = ws.scale[i];
        let inv_tau = 1.0 / tau;
        if !(tau > 0.0 && tau.is_finite() && inv_tau.is_finite()) {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "transformation warm start scale at row {i} is {tau:e}; the affine seed \
                     needs a positive finite scale with a representable reciprocal"
                ),
            }
            .into());
        }
        target_h[i] = (response[i] - ws.location[i]) * inv_tau - offset[i];
        target_hp[i] = inv_tau;
    }

    // Seed the direct monotone shape rows with one covariate vector, scaled so the start's
    // weighted average derivative matches the target's, then solve only the unconstrained
    // location row in coefficient space.
    let zero_offset = Array1::<f64>::zeros(n);
    let log_lambdas = Array1::<f64>::zeros(covariate_penalties.len());
    let weight_sum = weights.iter().copied().sum::<f64>();
    if !(weight_sum.is_finite() && weight_sum > 0.0) {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: "SCOP warm start requires positive finite total weight".to_string(),
        }
        .into());
    }
    let mean_target_hp = weights
        .iter()
        .zip(target_hp.iter())
        .map(|(&w, &hp)| w * hp)
        .sum::<f64>()
        / weight_sum;
    if !(mean_target_hp.is_finite() && mean_target_hp > 0.0) {
        return Err(TransformationNormalError::NonFinite {
            reason: format!(
                "SCOP warm start derivative target is not positive finite: {mean_target_hp}"
            ),
        }
        .into());
    }

    // THE SHAPE SEED'S DIRECTION MUST BE INSIDE THE CONE AT EVERY ROW, not on average (gam#4567).
    //
    // Every shape row gets the same covariate vector `a`, so `α_k(x) = ψ(x)ᵀa` for every k and
    // `h'(y, x) = (Σ_{k≥1} M_k(y))·ψ(x)ᵀa`. The response derivative basis is non-negative, so
    // this start is monotone at row `i` exactly when `ψ(x_i)ᵀa ≥ 0`, and the family's factored
    // monotonicity cone (`block_linear_constraints`: `α_k(x_i) = ψ_iᵀA[k,:] ≥ 0`) asks that of
    // EVERY row. The only check here was on the weighted MEAN of `unit_shape_hp` below, which
    // stays positive whenever the positive rows outweigh the negative ones: a per-row
    // requirement verified by an average is not verified.
    //
    // `a = e_0` is such a vector exactly when the design's first column is positive on every
    // row. In the standard term-collection layout `[intercept | linear | random | smooth]` it is
    // the intercept, so that holds and this function keeps producing the seed it always
    // produced, coefficient for coefficient. It does NOT hold for a `ModelLevel::NoIntercept`
    // collection, where column 0 is the first centered smooth column and changes sign across the
    // rows by construction; there the seed was outside the cone at every negative row and the
    // family's own gate refused the fit.
    //
    // When column 0 is not usable, `a` is the design's own least-squares representation of the
    // constant field 1, through the same penalized projection this function already uses for the
    // location row. Whether THAT is inside the cone is a property of the design, checked per row
    // below and refused by name when it is not.
    let mut shape_direction = Array1::<f64>::zeros(p_cov);
    shape_direction[0] = 1.0;
    let leading_column = covariate_design.matrixvectormultiply(&shape_direction);
    let leading_column_is_positive = leading_column
        .iter()
        .all(|value| value.is_finite() && *value > 0.0);
    if !leading_column_is_positive {
        let ones = Array1::<f64>::ones(n);
        shape_direction = solve_penalizedweighted_projection(
            covariate_design,
            &zero_offset,
            &ones,
            weights,
            covariate_penalties,
            &log_lambdas,
            WARMSTART_PROJECTION_RIDGE_FLOOR,
        )?;
    }
    // The constraint is the cone's own field `ψᵀa`, not `h'`, whose fixed floor ε hides a
    // negative field wherever the response derivative basis happens to vanish, and not an
    // average of either.
    let shape_field = covariate_design.matrixvectormultiply(&shape_direction);
    let mut min_shape_field = f64::INFINITY;
    let mut min_shape_row = 0usize;
    for (row, value) in shape_field.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(TransformationNormalError::NonFinite {
                reason: format!("SCOP warm start shape field at row {row} is {value}"),
            }
            .into());
        }
        if value < min_shape_field {
            min_shape_field = value;
            min_shape_row = row;
        }
    }
    if !(min_shape_field >= 0.0) {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: format!(
                "SCOP warm start: no shape seed shared by the response rows lies inside the \
                 monotonicity cone on this covariate design; the design's closest constant field \
                 is {min_shape_field:.6e} at row {min_shape_row} (gam#4567)"
            ),
        }
        .into());
    }
    // Every shape row carries the same field, so a row's shape part of `h` and of
    // `h'` is that field times the row's shape column sum.
    let along_shapes = |rows: &Array2<f64>| -> Array1<f64> {
        let shapes = rows.slice(s![.., CTN_LOCATION_COLUMNS..]);
        shapes.sum_axis(ndarray::Axis(1)) * &shape_field
    };
    let unit_shape_hp = along_shapes(&basis.slope);
    let mean_unit_shape_hp = weights
        .iter()
        .zip(unit_shape_hp.iter())
        .map(|(&w, &hp)| w * hp)
        .sum::<f64>()
        / weight_sum;
    // The mean is the SCALE's denominator, not a feasibility claim: it matches the start's
    // average derivative to the target's. The per-row verdict above is what makes it monotone.
    if !(mean_unit_shape_hp.is_finite() && mean_unit_shape_hp > 0.0) {
        return Err(TransformationNormalError::NonFinite {
            reason: format!(
                "SCOP warm start unit shape derivative is not positive finite: {mean_unit_shape_hp}"
            ),
        }
        .into());
    }
    let alpha_const = mean_target_hp / mean_unit_shape_hp;
    if !(alpha_const.is_finite() && alpha_const > 0.0) {
        return Err(TransformationNormalError::NonFinite {
            reason: format!("SCOP warm start shape scale is not positive finite: {alpha_const}"),
        }
        .into());
    }
    // Scaling a non-negative field by a positive constant keeps every row non-negative, so the
    // start stays inside the cone at the matched derivative scale.
    let mut beta = Array1::<f64>::zeros(p_total);
    for k in CTN_LOCATION_COLUMNS..p_resp {
        for c in 0..p_cov {
            beta[k * p_cov + c] = alpha_const * shape_direction[c];
        }
    }

    let shape_h = along_shapes(&basis.value) * alpha_const;
    let location_target = &target_h - &shape_h;
    let location_beta = solve_penalizedweighted_projection(
        covariate_design,
        &zero_offset,
        &location_target,
        weights,
        covariate_penalties,
        &log_lambdas,
        1e-12,
    )?;
    for c in 0..p_cov {
        beta[c] = location_beta[c];
    }

    if beta.iter().any(|v| !v.is_finite()) {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: "SCOP warm start produced non-finite coefficients".to_string(),
        }
        .into());
    }
    Ok(beta)
}

pub(crate) fn estimate_default_warm_start(
    response: &Array1<f64>,
    weights: &Array1<f64>,
    covariate_design: &DesignMatrix,
    covariate_penalties: &[PenaltyMatrix],
) -> Result<TransformationWarmStart, String> {
    let n = response.len();
    if weights.len() != n {
        return Err(TransformationNormalError::InvalidInput {
            reason: format!(
                "transformation warm start weights length mismatch: response={}, weights={}",
                n,
                weights.len()
            ),
        }
        .into());
    }
    let zero_offset = Array1::zeros(n);
    let log_lambdas = Array1::zeros(covariate_penalties.len());
    let beta_location = solve_penalizedweighted_projection(
        covariate_design,
        &zero_offset,
        response,
        weights,
        covariate_penalties,
        &log_lambdas,
        WARMSTART_PROJECTION_RIDGE_FLOOR,
    )?;
    let location = covariate_design.matrixvectormultiply(&beta_location);
    let weight_sum = weights.iter().copied().sum::<f64>();
    if !(weight_sum.is_finite() && weight_sum > 0.0) {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: "transformation warm start requires positive finite total weight".to_string(),
        }
        .into());
    }
    let weighted_ss = response
        .iter()
        .zip(location.iter())
        .zip(weights.iter())
        .map(|((&y, &mu), &w)| {
            let resid = y - mu;
            w * resid * resid
        })
        .sum::<f64>();
    if !weighted_ss.is_finite() {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: "transformation warm start residual variance is not finite".to_string(),
        }
        .into());
    }
    let global_scale = (weighted_ss / weight_sum).sqrt();
    if !(global_scale > 0.0) {
        return Err(TransformationNormalError::DesignDegenerate {
            reason: "transformation warm start: the response has no residual variation about \
                     its projected location, so there is no scale to seed"
                .to_string(),
        }
        .into());
    }
    // `ln|y − μ| − E[ln|Z|]` estimates `ln τ` row by row. An exactly zero residual
    // has no log-magnitude and takes the pooled `ln τ̄` instead.
    let log_global_scale = global_scale.ln();
    let log_scale_target =
        Array1::from_iter(response.iter().zip(location.iter()).map(|(&y, &mu)| {
            let residual = (y - mu).abs();
            if residual > 0.0 {
                residual.ln() - STANDARD_NORMAL_MEAN_LOG_ABS
            } else {
                log_global_scale
            }
        }));
    let beta_log_scale = solve_penalizedweighted_projection(
        covariate_design,
        &zero_offset,
        &log_scale_target,
        weights,
        covariate_penalties,
        &log_lambdas,
        WARMSTART_PROJECTION_RIDGE_FLOOR,
    )?;
    let scale = covariate_design
        .matrixvectormultiply(&beta_log_scale)
        .mapv(f64::exp);
    if let Some((row, &value)) = scale
        .iter()
        .enumerate()
        .find(|(_, value)| !(**value > 0.0 && value.is_finite()))
    {
        return Err(TransformationNormalError::NonFinite {
            reason: format!(
                "transformation warm start log-scale seed at row {row} exponentiates to \
                 {value:e}, which is not a positive finite scale"
            ),
        }
        .into());
    }

    Ok(TransformationWarmStart { location, scale })
}

pub(crate) fn calibrate_transformation_scores(
    family: &TransformationNormalFamily,
    mut fit: UnifiedFitResult,
) -> Result<(UnifiedFitResult, TransformationScoreCalibration), String> {
    let Some(block_state) = fit.block_states.first() else {
        return Err(TransformationNormalError::InvalidInput {
            reason: "transformation score calibration requires one fitted block".to_string(),
        }
        .into());
    };
    let (p_resp, p_cov) = (family.p_resp(), family.p_cov());
    let p_total = p_resp * p_cov;
    if block_state.beta.len() != p_total {
        return Err(TransformationNormalError::InvalidInput {
            reason: format!(
                "transformation calibration beta length {} != p_resp({p_resp}) * p_cov({p_cov})",
                block_state.beta.len()
            ),
        }
        .into());
    }

    let row_quantities = family.row_quantities(&block_state.beta)?;
    let mut pit_values = Vec::with_capacity(family.n_obs());
    for i in 0..family.n_obs() {
        pit_values.push(
            transformation_normal_pit_score(row_quantities.h[i], TRANSFORMATION_SCORE_PIT_CLIP_EPS)
            .map_err(|err| {
                format!("transformation-normal fitted PIT score failed at row {i}: {err}")
            })?,
        );
    }
    let calibrated_h = Array1::from_vec(pit_values);
    if calibrated_h
        .iter()
        .any(|value| !value.is_finite() || value.abs() > TRANSFORMATION_NORMAL_H_ABS_MAX)
    {
        return Err(
            "transformation PIT calibration produced non-finite or out-of-range scores".to_string(),
        );
    }

    if let Some(state) = fit.block_states.first_mut() {
        state.eta = calibrated_h;
    }
    fit.log_likelihood = row_quantities.log_likelihood;
    fit.deviance = -2.0 * row_quantities.log_likelihood;
    Ok((fit, TransformationScoreCalibration::finite_support_pit()))
}
