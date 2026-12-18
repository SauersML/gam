use super::*;

pub(crate) fn validate_cov_block(
    name: &str,
    n: usize,
    b: &ParameterBlockInput,
) -> Result<(), SurvivalLocationScaleError> {
    if b.design.nrows() != n {
        bail_dim_sls!(
            "{name} design row mismatch: got {}, expected {n}",
            b.design.nrows()
        );
    }
    if b.offset.len() != n {
        bail_dim_sls!(
            "{name} offset length mismatch: got {}, expected {n}",
            b.offset.len()
        );
    }
    let p = b.design.ncols();
    validate_block_start(
        name,
        p,
        b.penalties.len(),
        b.initial_beta.as_ref(),
        b.initial_log_lambdas.as_ref(),
    )?;
    validate_block_penalties(name, p, &b.penalties)
}

/// A block's start has a coefficient per column and a log strength per penalty.
pub(crate) fn validate_block_start(
    name: &str,
    p: usize,
    k: usize,
    initial_beta: Option<&Array1<f64>>,
    initial_log_lambdas: Option<&Array1<f64>>,
) -> Result<(), SurvivalLocationScaleError> {
    if let Some(beta0) = initial_beta
        && beta0.len() != p
    {
        bail_dim_sls!(
            "{name} initial_beta length mismatch: got {}, expected {p}",
            beta0.len()
        );
    }
    if let Some(rho0) = initial_log_lambdas
        && rho0.len() != k
    {
        bail_dim_sls!(
            "{name} initial_log_lambdas length mismatch: got {}, expected {k}",
            rho0.len()
        );
    }
    Ok(())
}

/// Every penalty of a block acts on its `p` columns.
pub(crate) fn validate_block_penalties(
    name: &str,
    p: usize,
    penalties: &[gam_terms::penalty_spec::PenaltySpec],
) -> Result<(), SurvivalLocationScaleError> {
    for (idx, s) in penalties.iter().enumerate() {
        match s {
            gam_terms::penalty_spec::PenaltySpec::Block {
                local, col_range, ..
            } => {
                if col_range.end > p
                    || local.nrows() != col_range.len()
                    || local.ncols() != col_range.len()
                {
                    bail_dim_sls!(
                        "{name} penalty {idx} block shape mismatch: col_range={}..{}, local={}x{}, total_dim={p}",
                        col_range.start,
                        col_range.end,
                        local.nrows(),
                        local.ncols()
                    );
                }
            }
            gam_terms::penalty_spec::PenaltySpec::Dense(m) => {
                let (r, c) = m.dim();
                if r != p || c != p {
                    bail_dim_sls!("{name} penalty {idx} must be {p}x{p}, got {r}x{c}");
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_cov_block_kind(
    name: &str,
    n: usize,
    bk: &CovariateBlockKind,
) -> Result<(), SurvivalLocationScaleError> {
    match bk {
        CovariateBlockKind::Static(b) => validate_cov_block(name, n, b),
        CovariateBlockKind::TimeVarying(tv) => {
            if tv.design_covariates.nrows() != n {
                bail_dim_sls!(
                    "{name} time-varying covariate design row mismatch: got {}, expected {n}",
                    tv.design_covariates.nrows()
                );
            }
            if tv.time_basis_entry.nrows() != n || tv.time_basis_exit.nrows() != n {
                bail_dim_sls!(
                    "{name} time-varying time basis row mismatch: entry={}, exit={}, expected {n}",
                    tv.time_basis_entry.nrows(),
                    tv.time_basis_exit.nrows()
                );
            }
            if tv.time_basis_derivative_exit.nrows() != n {
                bail_dim_sls!(
                    "{name} time-varying derivative basis row mismatch: got {}, expected {n}",
                    tv.time_basis_derivative_exit.nrows()
                );
            }
            if tv.offset.len() != n {
                bail_dim_sls!(
                    "{name} time-varying offset length mismatch: got {}, expected {n}",
                    tv.offset.len()
                );
            }
            let p_cov = tv.design_covariates.ncols();
            let p_time = tv.time_basis_exit.ncols();
            if tv.time_basis_entry.ncols() != p_time {
                bail_dim_sls!(
                    "{name} time-varying time basis column mismatch: entry={}, exit={}",
                    tv.time_basis_entry.ncols(),
                    p_time
                );
            }
            if tv.time_basis_derivative_exit.ncols() != p_time {
                bail_dim_sls!(
                    "{name} time-varying derivative basis column mismatch: derivative={}, exit={}",
                    tv.time_basis_derivative_exit.ncols(),
                    p_time
                );
            }
            let p_tensor = p_cov * p_time;
            let k = tv.penalties.len();
            validate_block_start(
                &format!("{name} time-varying"),
                p_tensor,
                k,
                tv.initial_beta.as_ref(),
                tv.initial_log_lambdas.as_ref(),
            )?;
            for (idx, s) in tv.penalties.iter().enumerate() {
                let (r, c) = s.shape();
                if r != p_tensor || c != p_tensor {
                    bail_dim_sls!(
                        "{name} time-varying penalty {idx} must be {p_tensor}x{p_tensor}, got {r}x{c}"
                    );
                }
            }
            if !tv.nullspace_dims.is_empty() && tv.nullspace_dims.len() != k {
                bail_dim_sls!(
                    "{name} time-varying nullspace_dims length mismatch: got {}, expected {k}",
                    tv.nullspace_dims.len()
                );
            }
            if let Some(idx) = tv.nullspace_dims.iter().position(|&m| m > p_tensor) {
                bail_dim_sls!(
                    "{name} time-varying penalty {idx} declares nullity {} above its width {p_tensor}",
                    tv.nullspace_dims[idx]
                );
            }
            Ok(())
        }
    }
}

/// Build row-wise Kronecker product: each row of the result is
/// kron(cov_row[i,:], time_row[i,:]).
pub(crate) fn assert_rowwise_kronecker_dimensions(
    n: usize,
    p_resp: usize,
    p_cov: usize,
    context: &str,
) {
    assert!(
        p_resp > 0 && p_cov > 0,
        "{context} rowwise Kronecker dimensions must be non-empty: n={n}, p_resp={p_resp}, p_cov={p_cov}"
    );
}

pub(crate) fn rowwise_kronecker(
    cov_design: &DesignMatrix,
    time_basis: &Array2<f64>,
) -> DesignMatrix {
    let n = cov_design.nrows();
    let p_cov = cov_design.ncols();
    let p_time = time_basis.ncols();
    assert_rowwise_kronecker_dimensions(n, p_time, p_cov, "survival");
    let op = RowwiseKroneckerOperator::new(cov_design.clone(), shared_dense_arc(time_basis))
        .expect("rowwise kronecker design should have matched row counts");
    DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(op)))
}

pub(crate) fn design_column_tail(
    design: &DesignMatrix,
    first_col: usize,
    label: &str,
) -> Result<DesignMatrix, String> {
    let p = design.ncols();
    if first_col > p {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!("{label}: first retained column {first_col} exceeds design width {p}"),
        }
        .into());
    }
    if first_col == 0 {
        return Ok(design.clone());
    }
    let n = design.nrows();
    let active_p = p - first_col;
    if active_p == 0 {
        return Ok(DesignMatrix::from(Array2::<f64>::zeros((n, 0))));
    }

    let chunk_rows = (ROW_CHUNK_BYTE_BUDGET / (p.max(1) * std::mem::size_of::<f64>()))
        .max(1)
        .min(n.max(1));
    let mut out = Array2::<f64>::zeros((n, active_p));
    for start in (0..n).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(n);
        let chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| format!("{label}: failed to materialize design rows: {e}"))?;
        out.slice_mut(s![start..end, ..])
            .assign(&chunk.slice(s![.., first_col..]));
    }
    Ok(DesignMatrix::from(out))
}

pub(crate) fn drop_leading_initial_beta(
    beta: Option<Array1<f64>>,
    fixed_cols: usize,
    full_dim: usize,
    label: &str,
) -> Result<Option<Array1<f64>>, String> {
    let Some(beta) = beta else {
        return Ok(None);
    };
    if beta.len() != full_dim {
        return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
            "{label}: initial_beta length mismatch before identifiability reduction: got {}, expected {full_dim}",
            beta.len()
        ) }.into());
    }
    Ok(Some(beta.slice(s![fixed_cols..]).to_owned()))
}

pub(crate) fn expand_leading_fixed_beta(
    beta_active: &Array1<f64>,
    fixed_cols: usize,
    full_dim: usize,
    label: &str,
) -> Result<Array1<f64>, String> {
    if fixed_cols > full_dim {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "{label}: fixed column count {fixed_cols} exceeds full width {full_dim}"
            ),
        }
        .into());
    }
    let active_dim = full_dim - fixed_cols;
    if beta_active.len() != active_dim {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "{label}: active beta length mismatch: got {}, expected {active_dim}",
                beta_active.len()
            ),
        }
        .into());
    }
    if fixed_cols == 0 {
        return Ok(beta_active.clone());
    }
    let mut beta_full = Array1::<f64>::zeros(full_dim);
    beta_full.slice_mut(s![fixed_cols..]).assign(beta_active);
    Ok(beta_full)
}

pub(crate) fn drop_leading_penalty_columns(
    penalties: &[PenaltyMatrix],
    nullspace_dims: &[usize],
    initial_log_lambdas: Array1<f64>,
    fixed_cols: usize,
    full_dim: usize,
    label: &str,
) -> Result<(Vec<PenaltyMatrix>, Vec<usize>, Array1<f64>), String> {
    if fixed_cols > full_dim {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "{label}: fixed column count {fixed_cols} exceeds full penalty width {full_dim}"
            ),
        }
        .into());
    }
    if initial_log_lambdas.len() != penalties.len() {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "{label}: initial log-lambda length {} does not match {} penalties",
                initial_log_lambdas.len(),
                penalties.len()
            ),
        }
        .into());
    }
    if fixed_cols == 0 {
        return Ok((
            penalties.to_vec(),
            nullspace_dims.to_vec(),
            initial_log_lambdas,
        ));
    }

    let active_dim = full_dim - fixed_cols;
    if active_dim == 0 {
        return Ok((Vec::new(), Vec::new(), Array1::zeros(0)));
    }

    // The retained coefficients are `β = Tθ` with `T = I[:, fixed_cols..]`, so
    // each retained penalty is `TᵀST` and declares `dim(ker S ∩ range T)`, read
    // from the declared null basis (#3023). A block-local penalty whose block
    // lies wholly among the retained columns keeps its local matrix, and with it
    // its declaration, exactly.
    let structural_nullspace_available = nullspace_dims.len() == penalties.len();
    let mut selection = Array2::<f64>::zeros((full_dim, active_dim));
    for col in 0..active_dim {
        selection[[fixed_cols + col, col]] = 1.0;
    }
    let mut retained_penalties = Vec::new();
    let mut retained_nullspace_dims = Vec::new();
    let mut retained_log_lambdas = Vec::new();

    for (idx, penalty) in penalties.iter().enumerate() {
        if penalty.dim() != full_dim {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "{label}: penalty {idx} has dimension {}, expected {full_dim}",
                    penalty.dim()
                ),
            }
            .into());
        }

        let reduced = match penalty {
            PenaltyMatrix::Blockwise {
                local,
                factor,
                col_range,
                total_dim,
            } => {
                if *total_dim != full_dim {
                    return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
                        "{label}: blockwise penalty {idx} total_dim {total_dim} does not match {full_dim}"
                    ) }.into());
                }
                if col_range.end <= fixed_cols {
                    None
                } else {
                    let active_start = col_range.start.max(fixed_cols);
                    let active_end = col_range.end;
                    let local_start = active_start - col_range.start;
                    let local_end = active_end - col_range.start;
                    Some(PenaltyMatrix::Blockwise {
                        local: local
                            .slice(s![local_start..local_end, local_start..local_end])
                            .to_owned(),
                        factor: factor.as_ref().map(|factor| {
                            Arc::new(factor.slice(s![.., local_start..local_end]).to_owned())
                        }),
                        col_range: (active_start - fixed_cols)..(active_end - fixed_cols),
                        total_dim: active_dim,
                    })
                }
            }
            PenaltyMatrix::Dense(matrix) => {
                Some(PenaltyMatrix::Dense(
                    matrix
                        .slice(s![fixed_cols..full_dim, fixed_cols..full_dim])
                        .to_owned(),
                ))
            }
            PenaltyMatrix::Diagonal(diagonal) => Some(PenaltyMatrix::Diagonal(
                diagonal.slice(s![fixed_cols..full_dim]).to_owned(),
            )),
            PenaltyMatrix::KroneckerFactored { .. } => {
                let dense = penalty.to_dense();
                Some(PenaltyMatrix::Dense(
                    dense
                        .slice(s![fixed_cols..full_dim, fixed_cols..full_dim])
                        .to_owned(),
                ))
            }
            PenaltyMatrix::Labeled { label, inner } => {
                let dense = inner.to_dense();
                Some(
                    PenaltyMatrix::Dense(
                        dense
                            .slice(s![fixed_cols..full_dim, fixed_cols..full_dim])
                            .to_owned(),
                    )
                    .with_precision_label(label.clone()),
                )
            }
            PenaltyMatrix::Fixed { log_lambda, inner } => {
                let dense = inner.to_dense();
                Some(
                    PenaltyMatrix::Dense(
                        dense
                            .slice(s![fixed_cols..full_dim, fixed_cols..full_dim])
                            .to_owned(),
                    )
                    .with_fixed_log_lambda(*log_lambda),
                )
            }
        };

        if let Some(reduced) = reduced {
            if structural_nullspace_available {
                let declared = nullspace_dims[idx];
                let carried = match (penalty, &reduced) {
                    (
                        PenaltyMatrix::Blockwise { col_range, .. },
                        PenaltyMatrix::Blockwise {
                            col_range: reduced_range,
                            ..
                        },
                    ) if col_range.len() == reduced_range.len() => declared,
                    _ => {
                        let full_width = gam_problem::pulled_back_declared_nullity(
                            penalty, declared, &selection,
                        )
                        .map_err(|error| {
                            format!("{label}: penalty {idx} declared nullity pullback: {error}")
                        })?;
                        match &reduced {
                            // A block-local declaration counts only the local
                            // matrix's null space; the other axes are exactly null.
                            PenaltyMatrix::Blockwise {
                                col_range: reduced_range,
                                ..
                            } => full_width.saturating_sub(active_dim - reduced_range.len()),
                            _ => full_width,
                        }
                    }
                };
                retained_nullspace_dims.push(carried);
            }
            retained_penalties.push(reduced);
            retained_log_lambdas.push(initial_log_lambdas[idx]);
        }
    }

    Ok((
        retained_penalties,
        retained_nullspace_dims,
        Array1::from_vec(retained_log_lambdas),
    ))
}

/// The columns, penalties and start of a linear predictor, before any column is fixed.
pub(crate) struct PreparedCovBlock {
    pub(crate) designs: CovariateChannels,
    /// The same at entry and at exit, since it comes from other terms.
    pub(crate) offset: Array1<f64>,
    pub(crate) penalties: Vec<PenaltyMatrix>,
    pub(crate) nullspace_dims: Vec<usize>,
    pub(crate) initial_log_lambdas: Option<Array1<f64>>,
    pub(crate) initial_beta: Option<Array1<f64>>,
}

/// The designs of a linear predictor.
pub(crate) struct CovariateChannels {
    pub(crate) exit: DesignMatrix,
    /// At entry, and the derivative in time at exit, of a predictor that varies with time.
    pub(crate) moving: Option<[DesignMatrix; 2]>,
}

impl PreparedCovBlock {
    /// The designs and the solver's block without the first `fixed_cols` columns, whose
    /// coefficients stay at zero, and without any penalty where `unpenalized`.
    pub(crate) fn active(
        self,
        name: &str,
        fixed_cols: usize,
        unpenalized: bool,
        gauge_priority: u8,
    ) -> Result<(CovariateChannels, ParameterBlockSpec), String> {
        let label = format!("survival location-scale {name}");
        let full_ncols = self.designs.exit.ncols();
        let tail = |design: &DesignMatrix| {
            design_column_tail(design, fixed_cols, &format!("{label} design"))
        };
        let exit = tail(&self.designs.exit)?;
        let moving = match &self.designs.moving {
            Some([entry, rate]) => Some([tail(entry)?, tail(rate)?]),
            None => None,
        };
        let log_lambdas = initial_log_lambdas(&self.penalties, self.initial_log_lambdas)?;
        let (penalties, nullspace_dims, initial_log_lambdas) = drop_leading_penalty_columns(
            &self.penalties,
            &self.nullspace_dims,
            log_lambdas,
            fixed_cols,
            full_ncols,
            &format!("{label} penalties"),
        )?;
        let (penalties, nullspace_dims, initial_log_lambdas) = if unpenalized {
            (Vec::new(), Vec::new(), Array1::zeros(0))
        } else {
            (penalties, nullspace_dims, initial_log_lambdas)
        };
        let initial_beta =
            drop_leading_initial_beta(self.initial_beta, fixed_cols, full_ncols, &label)?;
        let (stacked_design, stacked_offset) = match &moving {
            Some([entry, rate]) => {
                let channels = vec![exit.clone(), entry.clone(), rate.clone()];
                let still = Array1::zeros(self.offset.len());
                (
                    Some(DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(
                        MultiChannelOperator::new(channels)?,
                    )))),
                    Some(gam_linalg::utils::stack_offsets(&[&self.offset, &self.offset, &still])),
                )
            }
            None => (None, None),
        };
        let spec = ParameterBlockSpec {
            name: name.to_string(),
            design: exit.clone(),
            offset: self.offset,
            penalties,
            nullspace_dims,
            initial_log_lambdas,
            initial_beta,
            gauge_priority,
            stacked_design,
            stacked_offset,
            ..ParameterBlockSpec::defaults()
        };
        Ok((CovariateChannels { exit, moving }, spec))
    }
}

pub(crate) fn prepare_cov_block_kind(
    bk: &CovariateBlockKind,
) -> Result<PreparedCovBlock, SurvivalLocationScaleError> {
    match bk {
        CovariateBlockKind::Static(b) => Ok(PreparedCovBlock {
            designs: CovariateChannels { exit: b.design.clone(), moving: None },
            offset: b.offset.clone(),
            penalties: {
                let p = b.design.ncols();
                b.penalties.iter().map(|spec| spec.to_penalty_matrix(p)).collect()
            },
            nullspace_dims: b.nullspace_dims.clone(),
            initial_log_lambdas: b.initial_log_lambdas.clone(),
            initial_beta: b.initial_beta.clone(),
        }),
        CovariateBlockKind::TimeVarying(tv) => {
            let over_time = |basis: &Array2<f64>| rowwise_kronecker(&tv.design_covariates, basis);
            Ok(PreparedCovBlock {
                designs: CovariateChannels {
                    exit: over_time(&tv.time_basis_exit),
                    moving: Some([
                        over_time(&tv.time_basis_entry),
                        over_time(&tv.time_basis_derivative_exit),
                    ]),
                },
                offset: tv.offset.clone(),
                penalties: tv.penalties.clone(),
                nullspace_dims: tv.nullspace_dims.clone(),
                initial_log_lambdas: tv.initial_log_lambdas.clone(),
                initial_beta: tv.initial_beta.clone(),
            })
        }
    }
}

/// Matrix-level replay primitive used when subject rows have already been
/// expanded over an explicit time grid.
pub fn replay_survival_covariate_channels(
    cov_design: &DesignMatrix,
    effective_offset: &Array1<f64>,
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    time_basis: Option<&SurvivalCovariateTimeBasis>,
    block_name: &str,
) -> Result<SurvivalCovariateReplayDesign, String> {
    if cov_design.nrows() != age_entry.len()
        || age_entry.len() != age_exit.len()
        || effective_offset.len() != age_entry.len()
    {
        return Err(format!(
            "{block_name} replay row mismatch: design={}, offset={}, entry={}, exit={}",
            cov_design.nrows(),
            effective_offset.len(),
            age_entry.len(),
            age_exit.len()
        ));
    }
    let Some(time_basis) = time_basis else {
        return Ok(SurvivalCovariateReplayDesign {
            design_exit: cov_design.clone(),
            design_entry: None,
            design_derivative_exit: None,
            offset: effective_offset.clone(),
        });
    };
    let template = crate::survival::construction::replay_time_varying_survival_covariate_template(
        age_entry, age_exit, time_basis, block_name,
    )?;
    let SurvivalCovariateTermBlockTemplate::TimeVarying {
        time_basis_entry,
        time_basis_exit,
        time_basis_derivative_exit,
        ..
    } = template
    else {
        return Err(format!(
            "{block_name} resolved time basis replay returned a static template"
        ));
    };
    Ok(SurvivalCovariateReplayDesign {
        design_exit: rowwise_kronecker(cov_design, &time_basis_exit),
        design_entry: Some(rowwise_kronecker(cov_design, &time_basis_entry)),
        design_derivative_exit: Some(rowwise_kronecker(cov_design, &time_basis_derivative_exit)),
        offset: effective_offset.clone(),
    })
}

pub(crate) fn build_survival_covariate_block_from_design(
    cov_design: &TermCollectionDesign,
    template: &SurvivalCovariateTermBlockTemplate,
    offset: &Array1<f64>,
    initial_log_lambdas: Option<Array1<f64>>,
) -> Result<CovariateBlockKind, String> {
    match template {
        SurvivalCovariateTermBlockTemplate::Static => {
            let effective_offset = cov_design
                .compose_offset(offset.view(), "survival location-scale covariate block")
                .map_err(|error| error.to_string())?;
            Ok(CovariateBlockKind::Static(ParameterBlockInput {
                design: cov_design.design.clone(),
                offset: effective_offset,
                penalties: cov_design
                    .penalties
                    .iter()
                    .map(gam_terms::penalty_spec::PenaltySpec::from_blockwise_ref)
                    .collect(),
                nullspace_dims: cov_design.nullspace_dims.clone(),
                initial_log_lambdas,
                initial_beta: None,
            }))
        }
        SurvivalCovariateTermBlockTemplate::TimeVarying {
            time_basis_entry,
            time_basis_exit,
            time_basis_derivative_exit,
            time_penalties,
            ..
        } => {
            if cov_design.affine_offset.iter().any(|value| *value != 0.0) {
                return Err(
                    "survival location-scale time-varying covariate blocks do not support \
                     non-zero smooth anchors: tensoring a scalar boundary lift over the time \
                     basis requires an explicit time-dependent anchor function"
                        .to_string(),
                );
            }
            let p_cov = cov_design.design.ncols();
            let design_covariates = cov_design.design.clone();
            // SPEC rule 5: each covariate penalty against the margin's mean Gram,
            // each margin penalty against the covariate Gram (`time_margin_metric`).
            let metric =
                crate::survival::time_margin_metric::TimeMarginPenaltyMetric::from_template(
                    template,
                    &cov_design.design,
                    cov_design.penalties.len(),
                    "survival location-scale time-varying covariate block",
                )?
                .ok_or_else(|| {
                    "a time-varying covariate template produced no time-margin metric".to_string()
                })?;
            if cov_design.nullspace_dims.len() != cov_design.penalties.len() {
                return Err(format!(
                    "survival location-scale time-varying covariate block has {} penalties but \
                     {} nullspace dimensions",
                    cov_design.penalties.len(),
                    cov_design.nullspace_dims.len()
                ));
            }
            let p_time = metric.time_gram.nrows();
            let mut penalties =
                Vec::with_capacity(cov_design.penalties.len() + time_penalties.len());
            let mut nullspace_dims = Vec::with_capacity(penalties.capacity());
            for (penalty, &local_nullity) in
                cov_design.penalties.iter().zip(&cov_design.nullspace_dims)
            {
                penalties.push(PenaltyMatrix::KroneckerFactored {
                    left: penalty.to_global(p_cov),
                    right: metric.time_gram.clone(),
                });
                // `local_nullity` is the block-local declaration; at the
                // covariate width the axes outside `col_range` are exactly null
                // too. `Ḡ_t` is the Gram of linearly independent B-splines, so it
                // is positive definite and `null(S ⊗ Ḡ_t) = null(S) ⊗ R^{p_t}`:
                // the declaration scales exactly by the time width (#3023).
                let covariate_nullity = local_nullity + (p_cov - penalty.col_range.len());
                nullspace_dims.push(covariate_nullity * p_time);
            }
            for s_time in time_penalties {
                penalties.push(PenaltyMatrix::KroneckerFactored {
                    left: metric.covariate_gram.clone(),
                    right: s_time.clone(),
                });
                // `G_x ⊗ S_t` has spectrum the products of its factors' spectra,
                // so its nullity is `p_x·p_t − rank(G_x)·rank(S_t)`, exactly as the
                // follow-up-varying slope declares its margin penalties (#3023).
                nullspace_dims.push(
                    crate::survival::time_margin_metric::kronecker_nullspace_dimension(
                        &metric.covariate_gram,
                        s_time,
                    )?,
                );
            }
            Ok(CovariateBlockKind::TimeVarying(
                TimeDependentCovariateBlockInput {
                    design_covariates,
                    time_basis_entry: time_basis_entry.clone(),
                    time_basis_exit: time_basis_exit.clone(),
                    time_basis_derivative_exit: time_basis_derivative_exit.clone(),
                    penalties,
                    nullspace_dims,
                    initial_log_lambdas,
                    initial_beta: None,
                    offset: offset.clone(),
                },
            ))
        }
    }
}

/// Survival time-varying tensorization adapter for the shared spatial-ψ engine.
///
/// A time-dependent survival covariate represents each spatial design row as the
/// rowwise-Kronecker of the (spatial) base row against three time bases — exit,
/// entry, and the exit-time derivative — stacked vertically, while each spatial
/// penalty is Kronecker-multiplied against the margin's mean Gram and the margin
/// penalties' covariate Gram moves with ψ (`time_margin_metric`). This is a *uniform*
/// coordinate change applied to every block the shared engine assembles, so we
/// invert the dependency: the engine owns the spatial-ψ block construction and
/// this adapter only supplies the tensorization via [`SpatialPsiBlockTransform`].
pub(crate) struct SurvivalTimeVaryingPsiTransform {
    pub(crate) time_basis_entry: Array2<f64>,
    pub(crate) time_basis_exit: Array2<f64>,
    pub(crate) time_basis_derivative_exit: Array2<f64>,
    pub(crate) metric: crate::survival::time_margin_metric::TimeMarginPenaltyMetric,
}

impl crate::spatial_psi_bridge::SpatialPsiBlockTransform for SurvivalTimeVaryingPsiTransform {
    fn transform_operator(
        &self,
        op: Arc<dyn crate::custom_family::CustomFamilyPsiDerivativeOperator>,
    ) -> Result<Arc<dyn crate::custom_family::CustomFamilyPsiDerivativeOperator>, String> {
        build_rowwise_kronecker_psi_operator(
            op,
            vec![
                shared_dense_arc(&self.time_basis_exit),
                shared_dense_arc(&self.time_basis_entry),
                shared_dense_arc(&self.time_basis_derivative_exit),
            ],
        )
        // Display boundary (gam#2689): `SpatialPsiBlockTransform` is declared
        // over `Result<_, String>`.
        .map_err(|error| error.to_string())
    }

    fn transform_penalty(
        &self,
        penalty: gam_problem::PenaltyPsiDerivative,
    ) -> gam_problem::PenaltyPsiDerivative {
        self.metric.covariate_penalty(&penalty.matrix).into()
    }

    fn owned_penalty_psi_components(
        &self,
        axes: &[crate::spatial_psi_bridge::SpatialPsiAxisDesign],
    ) -> Result<crate::spatial_psi_bridge::OwnedPenaltyPsiComponents, String> {
        crate::spatial_psi_bridge::SpatialPsiBlockTransform::owned_penalty_psi_components(
            &self.metric,
            axes,
        )
    }
}

/// Survival covariate spatial-ψ derivatives: a thin adapter over the shared
/// exact-derivative engine [`build_block_spatial_psi_derivatives_with_transform`].
/// The `Static` template emits blocks unchanged; the `TimeVarying` template
/// supplies a [`SurvivalTimeVaryingPsiTransform`] so the same engine produces the
/// time-tensorized blocks without re-implementing block assembly.
pub(crate) fn build_survival_covariate_block_psi_derivatives(
    data: ndarray::ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    template: &SurvivalCovariateTermBlockTemplate,
) -> Result<Option<Vec<CustomFamilyBlockPsiDerivative>>, String> {
    match template {
        SurvivalCovariateTermBlockTemplate::Static => {
            crate::spatial_psi_bridge::build_block_spatial_psi_derivatives(
                data,
                resolvedspec,
                design,
            )
        }
        SurvivalCovariateTermBlockTemplate::TimeVarying {
            time_basis_entry,
            time_basis_exit,
            time_basis_derivative_exit,
            ..
        } => {
            let metric =
                crate::survival::time_margin_metric::TimeMarginPenaltyMetric::from_template(
                    template,
                    &design.design,
                    design.penalties.len(),
                    "survival location-scale time-varying covariate block",
                )?
                .ok_or_else(|| {
                    "a time-varying covariate template produced no time-margin metric".to_string()
                })?;
            let transform = SurvivalTimeVaryingPsiTransform {
                time_basis_entry: time_basis_entry.clone(),
                time_basis_exit: time_basis_exit.clone(),
                time_basis_derivative_exit: time_basis_derivative_exit.clone(),
                metric,
            };
            crate::spatial_psi_bridge::build_block_spatial_psi_derivatives_with_transform(
                data,
                resolvedspec,
                design,
                &transform,
            )
        }
    }
}
