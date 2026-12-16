use super::*;

pub struct PreparedSurvivalTimeStack {
    pub eta_offset_entry: Array1<f64>,
    pub eta_offset_exit: Array1<f64>,
    pub derivative_offset_exit: Array1<f64>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub unloaded_hazard_exit: Array1<f64>,
    pub time_design_entry: gam_linalg::matrix::DesignMatrix,
    pub time_design_exit: gam_linalg::matrix::DesignMatrix,
    pub time_design_derivative_exit: gam_linalg::matrix::DesignMatrix,
    pub time_penalties: Vec<Array2<f64>>,
    pub time_nullspace_dims: Vec<usize>,
    pub timewiggle_build: Option<crate::survival::construction::SurvivalTimeWiggleBuild>,
    pub timewiggle_block: Option<TimeWiggleBlockInput>,
    /// Each time penalty's natural `log λ` REML seed: the log ratio of the mean Gram
    /// diagonal of the columns it penalizes (the exit time basis, or for a time
    /// wiggle the warp's Jacobian at the baseline predictor) to the penalty's mean
    /// diagonal. `None` when the time basis carries no penalty.
    pub time_initial_log_lambdas: Option<Array1<f64>>,
}

impl PreparedSurvivalTimeStack {
    /// The fit's time block on this stack, started from `initial_beta`.
    pub(crate) fn time_block(&self, initial_beta: Option<Array1<f64>>) -> TimeBlockInput {
        TimeBlockInput {
            design_entry: self.time_design_entry.clone(),
            design_exit: self.time_design_exit.clone(),
            design_derivative_exit: self.time_design_derivative_exit.clone(),
            offset_entry: self.eta_offset_entry.clone(),
            offset_exit: self.eta_offset_exit.clone(),
            derivative_offset_exit: self.derivative_offset_exit.clone(),
            penalties: self.time_penalties.clone(),
            nullspace_dims: self.time_nullspace_dims.clone(),
            initial_log_lambdas: self.time_initial_log_lambdas.clone(),
            initial_beta,
        }
    }

    /// Fill the wiggle's zero placeholder columns with the warp evaluated at the
    /// baseline, for a likelihood that is linear in its time coefficients. A family
    /// that evaluates the warp at its own moving time predictor keeps the zeros.
    pub(crate) fn realize_timewiggle(&mut self) -> Result<(), String> {
        let Some(TimeWiggleBlockInput { knots, degree, ncols }) = self.timewiggle_block.as_ref()
        else {
            return Ok(());
        };
        let warp = |eta: &Array1<f64>| {
            crate::wiggle::monotone_wiggle_basis_with_derivative_order(eta.view(), knots, *degree, 0)
        };
        let entry = warp(&self.eta_offset_entry)?;
        let exit = warp(&self.eta_offset_exit)?;
        let derivative = crate::survival::construction::build_survival_timewiggle_derivative_design(
            &self.eta_offset_exit,
            &self.derivative_offset_exit,
            knots,
            *degree,
        )?;
        for (design, columns) in [
            (&mut self.time_design_entry, entry),
            (&mut self.time_design_exit, exit),
            (&mut self.time_design_derivative_exit, derivative),
        ] {
            let mut dense = design.to_dense();
            let base = dense.ncols() - ncols;
            dense.slice_mut(s![.., base..]).assign(&columns);
            *design = gam_linalg::matrix::DesignMatrix::from(dense);
        }
        Ok(())
    }
}

pub fn prepare_survival_time_stack(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    baseline_cfg: &crate::survival::construction::SurvivalBaselineConfig,
    likelihood_mode: SurvivalLikelihoodMode,
    inverse_link: Option<&InverseLink>,
    time_anchor: f64,
    derivative_guard: f64,
    time_build: &crate::survival::construction::SurvivalTimeBuildOutput,
    effective_timewiggle: Option<&LinkWiggleFormulaSpec>,
    latent_loading: Option<crate::survival::lognormal_kernel::HazardLoading>,
) -> Result<PreparedSurvivalTimeStack, String> {
    let (
        mut eta_offset_entry,
        mut eta_offset_exit,
        mut derivative_offset_exit,
        unloaded_mass_entry,
        unloaded_mass_exit,
        unloaded_hazard_exit,
    ) = if let Some(loading) = latent_loading {
        let offsets =
            build_latent_survival_baseline_offsets(age_entry, age_exit, baseline_cfg, loading)?;
        (
            offsets.loaded_eta_entry,
            offsets.loaded_eta_exit,
            offsets.loaded_derivative_exit,
            offsets.unloaded_mass_entry,
            offsets.unloaded_mass_exit,
            offsets.unloaded_hazard_exit,
        )
    } else {
        // A Linear target has no parametric offset for any likelihood: the time
        // I-spline IS the baseline. Marginal slope used to offset a Linear target
        // by a data-seeded Weibull (scale = mean positive exit, shape 1; gam#797)
        // to start the `-d·log(qd1)` barrier interior. An offset is part of the
        // model, not a starting point: the time coefficients are held `≥ 0` and
        // both time penalties shrink them toward zero, so the fitted index was
        // that Weibull plus a level, and REML railed both time penalties to reach
        // it. On a landmarked cohort with a 3 %/y hazard it predicted a third of
        // the half-year risk (gnomon#2336). The interior start now comes from the
        // coefficients — the #2627 pilot warm start — so the represented class
        // (every nondecreasing function of log time, with linear tails) and its
        // shrinkage target do not depend on a seed.
        let (eta_offset_entry, eta_offset_exit, derivative_offset_exit) =
            build_survival_time_offsets_for_likelihood(
                age_entry,
                age_exit,
                baseline_cfg,
                likelihood_mode,
                inverse_link,
            )?;
        let n = age_entry.len();
        (
            eta_offset_entry,
            eta_offset_exit,
            derivative_offset_exit,
            Array1::zeros(n),
            Array1::zeros(n),
            Array1::zeros(n),
        )
    };
    add_survival_time_derivative_guard_offset(
        age_entry,
        age_exit,
        time_anchor,
        derivative_guard,
        &mut eta_offset_entry,
        &mut eta_offset_exit,
        &mut derivative_offset_exit,
    )?;
    let timewiggle_build = if let Some(cfg) = effective_timewiggle {
        Some(build_survival_timewiggle_from_baseline(
            &eta_offset_entry,
            &eta_offset_exit,
            &derivative_offset_exit,
            cfg,
        )?)
    } else {
        None
    };
    let mut time_design_entry = time_build.x_entry_time.clone();
    let mut time_design_exit = time_build.x_exit_time.clone();
    let mut time_design_derivative_exit = time_build.x_derivative_time.clone();
    let mut time_penalties = time_build.penalties.clone();
    let mut time_nullspace_dims = time_build.nullspace_dims.clone();
    let mut timewiggle_block = None;
    if let Some(wiggle) = timewiggle_build.as_ref() {
        let p_base = time_design_exit.ncols();
        append_zero_tail_columns(
            &mut time_design_entry,
            &mut time_design_exit,
            &mut time_design_derivative_exit,
            wiggle.ncols,
        );
        for (idx, penalty) in wiggle.penalties.iter().enumerate() {
            let mut embedded = Array2::<f64>::zeros((p_base + wiggle.ncols, p_base + wiggle.ncols));
            embedded
                .slice_mut(s![
                    p_base..p_base + wiggle.ncols,
                    p_base..p_base + wiggle.ncols
                ])
                .assign(penalty);
            time_penalties.push(embedded);
            time_nullspace_dims.push(wiggle.nullspace_dims.get(idx).copied().unwrap_or(0));
        }
        timewiggle_block = Some(TimeWiggleBlockInput {
            knots: wiggle.knots.clone(),
            degree: wiggle.degree,
            ncols: wiggle.ncols,
        });
    }
    // Each penalty is seeded against the columns it acts on. The time design's
    // wiggle tail is a zero placeholder, because the family evaluates the warp
    // dynamically, so a wiggle penalty is seeded against the warp's Jacobian at
    // the baseline predictor, B(h₀(t_exit)). The marginal-slope family seeds its
    // time block through the same two functions (#3061).
    let time_initial_log_lambdas = if time_penalties.is_empty() {
        None
    } else {
        let acting_exit = crate::survival::marginal_slope::time_block_acting_exit_design(
            &time_design_exit,
            eta_offset_exit.view(),
            timewiggle_block.as_ref(),
        )?;
        Some(Array1::from_vec(
            crate::survival::marginal_slope::time_block_log_lambda_seeds(
                &acting_exit,
                &time_penalties,
                timewiggle_block.as_ref().map_or(0, |wiggle| wiggle.ncols),
            )?,
        ))
    };
    Ok(PreparedSurvivalTimeStack {
        eta_offset_entry,
        eta_offset_exit,
        derivative_offset_exit,
        unloaded_mass_entry,
        unloaded_mass_exit,
        unloaded_hazard_exit,
        time_design_entry,
        time_design_exit,
        time_design_derivative_exit,
        time_penalties,
        time_nullspace_dims,
        timewiggle_build,
        timewiggle_block,
        time_initial_log_lambdas,
    })
}
