use super::*;
use crate::survival::construction::{
    SavedSurvivalTimeBasis, SurvivalBaselineConfig, SurvivalTimeBuildOutput,
    parse_survival_distribution, survival_baseline_targetname, survival_likelihood_modename,
};
use crate::survival::location_scale::ResidualDistribution;
use crate::survival::lognormal_kernel::HazardLoading;

/// The times, events and weights of a survival response.
struct SurvivalRows {
    entry: Array1<f64>,
    /// The exit time, or the left end `L` of `SurvInterval(L, R, event)`.
    exit: Array1<f64>,
    /// The right end `R` of an interval-censored response. A row without an event
    /// is right-censored at `L`; its `R` is not read and is set to `L`.
    right: Option<Array1<f64>>,
    event: Array1<f64>,
    codes: Array1<u8>,
    weights: Array1<f64>,
}

impl SurvivalRows {
    /// Without an entry column (`Surv(time, event)`) every row enters at time zero.
    fn read(
        data: &Dataset,
        col_map: &HashMap<String, usize>,
        config: &FitConfig,
        entry_col: Option<&str>,
        exit_col: &str,
        event_col: &str,
        right_col: Option<&str>,
    ) -> Result<Self, WorkflowError> {
        let column = |name: &str, role: &str| {
            resolve_role_col(col_map, name, role).map(|index| data.values.column(index))
        };
        let raw_entry = entry_col.map(|name| column(name, "entry")).transpose()?;
        let raw_exit = column(exit_col, "exit")?;
        let event = column(event_col, "event")?.to_owned();
        let codes = event
            .iter()
            .enumerate()
            .map(|(row, &value)| crate::survival::survival_event_code_from_value(value, row))
            .collect::<Result<Array1<u8>, _>>()?;
        let (entry, exit): (Vec<f64>, Vec<f64>) = raw_exit
            .iter()
            .enumerate()
            .map(|(row, &exit)| {
                let entry = raw_entry.as_ref().map_or(0.0, |entry| entry[row]);
                normalize_survival_time_pair(entry, exit, row)
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let exit = Array1::from_vec(exit);
        let right = match right_col {
            None => None,
            Some(name) => {
                let mut right = column(name, "interval right")?.to_owned();
                for (row, right) in right.iter_mut().enumerate() {
                    if event[row] < 0.5 {
                        *right = exit[row];
                    } else if !right.is_finite() || *right <= exit[row] {
                        // The interval holds the mass `S(L) - S(R)`, zero at `R == L` (#2277).
                        return Err(WorkflowError::InvalidConfig {
                            reason: format!(
                                "SurvInterval(L, R, event) requires a finite R > L on bracketed rows (event >= 1); row {} has L={}, R={right}",
                                row + 1,
                                exit[row]
                            ),
                        });
                    }
                }
                Some(right)
            }
        };
        Ok(Self {
            entry: Array1::from_vec(entry),
            exit,
            right,
            event,
            codes,
            weights: resolve_fit_weight_column(data, col_map, config.weight_column.as_deref())?,
        })
    }

    /// Refuse rows on which a hazard has no event score, and so is unidentified: no
    /// event, or a cause without one, or only events of weight zero, which every
    /// kernel drops (#789, #2276).
    fn require_events(
        &self,
        mode: SurvivalLikelihoodMode,
        cause_count: usize,
    ) -> Result<(), WorkflowError> {
        let mut mass = vec![0.0; cause_count + 1];
        for (&code, &weight) in self.codes.iter().zip(&self.weights) {
            mass[usize::from(code)] += weight;
        }
        if !(mass[1..].iter().sum::<f64>() > 0.0) {
            let model = match mode {
                SurvivalLikelihoodMode::MarginalSlope => "survival marginal-slope",
                _ => "survival fit",
            };
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "{model} requires at least one target event with positive weight; every event-coded row is absent or zero-weighted, so the weighted likelihood has no event score and cannot identify the hazard"
                ),
            });
        }
        if let Some(cause) = (1..=cause_count).find(|&cause| !(mass[cause] > 0.0)) {
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "cause-specific competing risks: cause {cause} of {cause_count} has no target event with positive weight, so its cause-specific hazard block is unidentifiable; every code-{cause} row is absent or zero-weighted"
                ),
            });
        }
        Ok(())
    }
}

/// The survival likelihood of a request. An unset one is `transformation`, unless
/// the request asks for a part only the location-scale fit has: a flexed link
/// (`linkwiggle(...)`) or a log-sigma predictor (`noise_formula`). A likelihood
/// that is named is never swapped.
fn resolve_survival_mode(
    parsed: &ParsedFormula,
    config: &FitConfig,
) -> Result<SurvivalLikelihoodMode, WorkflowError> {
    if config.survival_likelihood.is_none()
        && (parsed.linkwiggle.is_some() || config.noise_formula.is_some())
    {
        return Ok(SurvivalLikelihoodMode::LocationScale);
    }
    Ok(parse_survival_likelihood_mode(config.resolved_survival_likelihood())?)
}

/// The residual law a request names: the formula's `survmodel(distribution=...)`,
/// or a `survival_distribution` other than the default.
fn named_residual_law<'r>(parsed: &'r ParsedFormula, config: &'r FitConfig) -> Option<&'r str> {
    let argument = config.survival_distribution.trim();
    parsed
        .survivalspec
        .as_ref()
        .and_then(|spec| spec.survival_distribution.as_deref())
        .or((!argument.eq_ignore_ascii_case(&FitConfig::default().survival_distribution))
            .then_some(argument))
}

/// Refuse every part of the request that the chosen likelihood does not read. It
/// would be dropped, and another model fitted than the one asked for.
fn refuse_what_the_likelihood_does_not_read(
    parsed: &ParsedFormula,
    config: &FitConfig,
    mode: SurvivalLikelihoodMode,
    interval: bool,
    cause_count: usize,
) -> Result<(), WorkflowError> {
    use SurvivalLikelihoodMode::*;
    // Each likelihood here fits one hazard per cause, the net risk. A crude risk
    // combines the cause-specific hazards.
    let spec = parsed.survivalspec.as_ref().and_then(|spec| spec.spec.as_deref());
    if let Some(spec) = spec.filter(|spec| !spec.eq_ignore_ascii_case("net")) {
        let reason = if spec.eq_ignore_ascii_case("crude") {
            "survival spec 'crude' is not supported by the one-hazard fitter; use survmodel(spec=net) and compute crude risk from separate cause-specific hazards"
                .to_string()
        } else {
            format!(
                "unsupported survmodel(spec='{}'); only spec=net is accepted by the one-hazard fitter",
                spec.to_ascii_lowercase()
            )
        };
        return Err(WorkflowError::InvalidConfig { reason });
    }
    let chosen = format!("survival_likelihood='{}'", survival_likelihood_modename(mode));
    let time_margin = |name: &str, owner, block: &str| {
        format!(
            "{name} applies to the survival {} likelihood; {chosen} has no {block} block to vary along follow-up",
            survival_likelihood_modename(owner)
        )
    };
    let instead_of_timewiggle = match mode {
        Transformation => "; its baseline already carries a penalized monotone spline in time",
        Weibull => {
            "; for a baseline that departs from a Weibull use survival_likelihood='transformation'"
        }
        LocationScale => {
            "; to estimate its time warp, as a penalized monotone spline, let the scale vary with noise_formula"
        }
        _ => "",
    };
    let residual_law = named_residual_law(parsed, config);
    // The marginal-slope kernel is probit, so naming the Gaussian law there is true.
    let names_probit_law = mode == MarginalSlope
        && residual_law.map(parse_survival_distribution).transpose()?
            == Some(ResidualDistribution::Gaussian);
    // What the request carries, the likelihoods that read it, and the refusal.
    let parts: [(bool, &[SurvivalLikelihoodMode], String); 11] = [
        (
            config.noise_formula.is_some(),
            &[LocationScale],
            format!(
                "noise_formula requires the survival location-scale likelihood; {chosen} has no log-sigma predictor"
            ),
        ),
        (
            config.noise_offset_column.is_some(),
            &[LocationScale, MarginalSlope],
            format!(
                "noise_offset_column is supported only for survival location-scale or marginal-slope; {chosen} has no log-sigma or slope predictor"
            ),
        ),
        (
            interval,
            &[Latent],
            format!(
                "interval-censored SurvInterval(L, R, event) is only defined for the latent \
                 hazard-window survival likelihood (its kernel carries the log[S(L) − S(R)] \
                 interval contribution); got {chosen}"
            ),
        ),
        (
            cause_count > 1,
            &[Transformation, Weibull],
            format!(
                "cause-specific competing risks with {cause_count} causes are currently supported for survival_likelihood='transformation' and 'weibull'; got {chosen}"
            ),
        ),
        (
            parsed.linkwiggle.is_some(),
            &[LocationScale, MarginalSlope],
            format!("linkwiggle(...) is not defined for {chosen}"),
        ),
        (
            parsed.timewiggle.is_some(),
            &[MarginalSlope],
            format!("timewiggle(...) is not defined for {chosen}{instead_of_timewiggle}"),
        ),
        (
            residual_law.is_some() && !names_probit_law,
            &[LocationScale],
            format!(
                "a residual distribution (survival_distribution or survmodel(distribution=...)) is read only by the survival location-scale likelihood; {chosen} does not use the one named"
            ),
        ),
        (
            config.threshold_time_k.is_some(),
            &[LocationScale],
            time_margin("threshold_time_k", LocationScale, "threshold"),
        ),
        (
            config.sigma_time_k.is_some(),
            &[LocationScale],
            time_margin("sigma_time_k", LocationScale, "log-sigma"),
        ),
        (
            config.slope_time_k.is_some(),
            &[MarginalSlope],
            time_margin("slope_time_k", MarginalSlope, "slope"),
        ),
        (
            config.frailty.is_active(),
            &[MarginalSlope, Latent, LatentBinary],
            format!("frailty is not supported for {chosen}"),
        ),
    ];
    for (present, readers, reason) in parts {
        if present && !readers.contains(&mode) {
            return Err(WorkflowError::InvalidConfig { reason });
        }
    }
    let one_hazard = matches!(mode, Transformation | Weibull);
    reject_unrealized_precision_priors(config, &chosen, one_hazard)?;
    if !matches!(mode, LocationScale | MarginalSlope) {
        refuse_link_spellings(parsed.linkspec.as_ref(), config, &chosen)?;
    }
    Ok(())
}

/// Refuse a baseline parameter its target does not have, and a time basis chosen
/// for a fit that builds none.
fn refuse_unread_baseline_settings(
    parsed: &ParsedFormula,
    config: &FitConfig,
    mode: SurvivalLikelihoodMode,
    baseline: &SurvivalBaselineConfig,
) -> Result<(), WorkflowError> {
    let refuse = |reason: String| Err(WorkflowError::InvalidConfig { reason });
    let target = config.baseline_target.trim().to_ascii_lowercase();
    let weibull = mode == SurvivalLikelihoodMode::Weibull;
    if weibull && !matches!(target.as_str(), "linear" | "weibull") {
        return refuse(format!(
            "survival_likelihood='weibull' has a Weibull baseline, so baseline_target='{target}' would be ignored"
        ));
    }
    for (name, given, read) in [
        ("baseline_scale", config.baseline_scale, weibull || baseline.scale.is_some()),
        ("baseline_shape", config.baseline_shape, weibull || baseline.shape.is_some()),
        ("baseline_rate", config.baseline_rate, baseline.rate.is_some()),
        ("baseline_makeham", config.baseline_makeham, baseline.makeham.is_some()),
    ] {
        if given.is_some() && !read {
            let target = if weibull { "weibull" } else { target.as_str() };
            return refuse(format!(
                "{name} is not a parameter of a '{target}' baseline and would be ignored"
            ));
        }
    }
    let changed = changed_time_basis_settings(config);
    if !changed.is_empty() && (weibull || parsed.timewiggle.is_some()) {
        let fit = if weibull { "survival_likelihood='weibull'" } else { "timewiggle(...)" };
        return refuse(format!(
            "{} would be ignored: with {fit} the parametric baseline is the whole time structure and there is no time basis to choose",
            changed.join(", ")
        ));
    }
    Ok(())
}

/// A checked survival request. Each likelihood builds its fit request from it.
struct SurvivalModel<'a, 'r> {
    parsed: &'r ParsedFormula,
    data: &'a Dataset,
    col_map: &'r HashMap<String, usize>,
    config: &'r FitConfig,
    mode: SurvivalLikelihoodMode,
    rows: SurvivalRows,
    baseline: SurvivalBaselineConfig,
    time_anchor: f64,
}

type SurvivalFitRequest<'a> = (FitRequest<'a>, SavedSurvivalTimeBasis);

impl<'a> SurvivalModel<'a, '_> {
    fn terms(
        &self,
        terms: &[ParsedTerm],
        col_map: &HashMap<String, usize>,
        notes: &mut FitNotes,
    ) -> Result<TermCollectionSpec, WorkflowError> {
        build_termspec_with_geometry_and_overrides(
            terms,
            self.data,
            col_map,
            notes,
            self.config.scale_dimensions,
            self.config.smooth_overrides.as_ref(),
            None,
        )
    }

    /// The terms of one marginal-slope surface, in which `z` names its score.
    fn surface(
        &self,
        terms: &[ParsedTerm],
        z_column: &str,
        label: &str,
        notes: &mut FitNotes,
        unidentified: &mut Vec<UnidentifiedScalarTerm>,
    ) -> Result<TermCollectionSpec, WorkflowError> {
        let col_map = column_map_with_alias(self.col_map, "z", z_column);
        let mut spec = self.terms(terms, &col_map, notes)?;
        unidentified.extend(prune_unidentified_linear_terms_for_marginal_slope(
            &mut spec, self.data, label, notes,
        )?);
        Ok(spec)
    }

    fn offset(&self, column: Option<&str>) -> Result<Array1<f64>, WorkflowError> {
        resolve_offset_column(self.data, self.col_map, column)
    }

    /// A block's margin along follow-up. The threshold, log-sigma and slope blocks
    /// share this one knot rule, degree check and replay (gam#2765, gam#2767).
    fn time_margin(
        &self,
        k: Option<usize>,
        degree: usize,
        block: &str,
    ) -> Result<SurvivalCovariateTermBlockTemplate, WorkflowError> {
        Ok(match k {
            Some(k) => build_time_varying_survival_covariate_template(
                &self.rows.entry,
                &self.rows.exit,
                k,
                degree,
                block,
            )?,
            None => SurvivalCovariateTermBlockTemplate::Static,
        })
    }

    /// The fit's time basis. A Weibull baseline is its log-time slope. With
    /// `timewiggle(...)` the parametric baseline and its warp are the whole time
    /// structure, so there is no further basis.
    fn time_basis(&self) -> Result<SurvivalTimeBuildOutput, WorkflowError> {
        if self.parsed.timewiggle.is_some() {
            return Ok(self.centred_time_basis(&self.rows.exit, SurvivalTimeBasisConfig::None)?);
        }
        if self.mode == SurvivalLikelihoodMode::Weibull {
            return Ok(self.centred_time_basis(&self.rows.exit, SurvivalTimeBasisConfig::Linear)?);
        }
        let basis = parse_survival_time_basis_config(
            &self.config.time_basis,
            self.config.time_degree,
            self.config.time_num_internal_knots,
        )?;
        let build = self.centred_time_basis(&self.rows.exit, basis)?;
        require_structural_survival_time_basis(&build.basisname, "workflow survival fitting")?;
        Ok(build)
    }

    fn centred_time_basis(
        &self,
        exit: &Array1<f64>,
        basis: SurvivalTimeBasisConfig,
    ) -> Result<SurvivalTimeBuildOutput, String> {
        let mut build = build_survival_time_basis(
            &self.rows.entry,
            exit,
            basis,
            Some(self.config.time_num_internal_knots),
        )?;
        let anchor_row =
            evaluate_survival_time_basis_row(self.time_anchor, &frozen_time_basis(&build)?)?;
        center_survival_time_designs_at_anchor(
            &mut build.x_entry_time,
            &mut build.x_exit_time,
            &anchor_row,
        )?;
        Ok(build)
    }

    fn derivative_guard(&self) -> f64 {
        survival_derivative_guard_for_likelihood(self.mode)
    }

    fn time_stack(
        &self,
        exit: &Array1<f64>,
        build: &SurvivalTimeBuildOutput,
        inverse_link: Option<&InverseLink>,
        loading: Option<HazardLoading>,
    ) -> Result<PreparedSurvivalTimeStack, String> {
        prepare_survival_time_stack(
            &self.rows.entry,
            exit,
            &self.baseline,
            self.mode,
            inverse_link,
            self.time_anchor,
            self.derivative_guard(),
            build,
            self.parsed.timewiggle.as_ref(),
            loading,
        )
    }

    fn transformation(self, notes: &mut FitNotes) -> Result<SurvivalFitRequest<'a>, WorkflowError> {
        let config = self.config;
        let weibull_seed = if self.mode == SurvivalLikelihoodMode::Weibull {
            let scale = config
                .baseline_scale
                .unwrap_or_else(|| positive_survival_time_seed(&self.rows.exit));
            let shape = config.baseline_shape.unwrap_or(1.0);
            if !scale.is_finite() || scale <= 0.0 || !shape.is_finite() || shape <= 0.0 {
                return Err(WorkflowError::InvalidConfig {
                    reason: "weibull survival fit requires finite positive baseline_scale and baseline_shape"
                        .to_string(),
                });
            }
            Some((scale, shape))
        } else {
            None
        };
        let time_build = self.time_basis()?;
        let saved = SavedSurvivalTimeBasis::from_build(&time_build, self.time_anchor);
        let covariate_spec = self.terms(&self.parsed.terms, self.col_map, notes)?;
        let covariate_offset = self.offset(config.offset_column.as_deref())?;
        let request = SurvivalTransformationFitRequest {
            data: self.data.values.view(),
            spec: SurvivalTransformationTermSpec {
                age_entry: self.rows.entry,
                age_exit: self.rows.exit,
                event_target: self.rows.codes,
                weights: self.rows.weights,
                covariate_spec,
                covariate_offset,
                baseline_cfg: self.baseline,
                likelihood_mode: self.mode,
                time_anchor: self.time_anchor,
                time_build,
                weibull_seed,
                penalty_block_gamma_priors: config.penalty_block_gamma_priors.clone(),
            },
            persistent_warm_start_store: config.persistent_warm_start_store.clone(),
        };
        Ok((FitRequest::SurvivalTransformation(request), saved))
    }

    /// The inverse link of a location-scale fit and the deviation that flexes it.
    ///
    /// `survmodel(distribution=...)` in the formula names the residual law, as
    /// `survival_distribution` does in the configuration, and the formula wins.
    /// The formula's `link(...)` with its initialization options names the
    /// inverse link, as `link` does; both are read, and a `link` argument that
    /// names a different link from the formula's is refused by name. A fit
    /// without a link takes its inverse link from the residual law.
    fn location_scale_link(
        &self,
    ) -> Result<(InverseLink, Option<LinkWiggleFormulaSpec>), WorkflowError> {
        let formula_link = self.parsed.linkspec.as_ref();
        let argument = self.config.link.as_deref();
        let choice = resolve_link_spellings(formula_link, argument, self.config.flexible_link)?;
        if let Some(law) = named_residual_law(self.parsed, self.config).filter(|_| choice.is_some())
        {
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "a link already fixes the residual law, so the distribution '{law}' would be ignored; name one of the two"
                ),
            });
        }
        let inverse_link = crate::survival::construction::parse_survival_inverse_link(
            crate::survival::construction::SurvivalInverseLinkInput {
                link: formula_link.map(|spec| spec.link.as_str()).or(argument),
                mixture_rho: formula_link.and_then(|spec| spec.mixture_rho.as_deref()),
                sas_init: formula_link.and_then(|spec| spec.sas_init.as_deref()),
                beta_logistic_init: formula_link
                    .and_then(|spec| spec.beta_logistic_init.as_deref()),
                survival_distribution: self
                    .parsed
                    .survivalspec
                    .as_ref()
                    .and_then(|spec| spec.survival_distribution.as_deref())
                    .unwrap_or(&self.config.survival_distribution),
            },
        )?;
        // `loglog` and `cauchit` are single-component mixtures, not links a link
        // deviation can flex (gam#3298).
        let fixed = choice.as_ref().filter(|choice| {
            choice.mixture_components.is_none()
                && matches!(choice.link, LinkFunction::LogLog | LinkFunction::Cauchit)
        });
        if let Some(choice) = fixed
            && matches!(choice.mode, gam_terms::inference::formula_dsl::LinkMode::Flexible)
        {
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "a survival {} link is a single-component mixture, not a link a link \
                     deviation can flex, so flexible(...) and flexible_link=True are refused \
                     for it; use the plain {} link",
                    choice.link.name(),
                    choice.link.name()
                ),
            });
        }
        let flexed = if fixed.is_some() { None } else { choice.as_ref() };
        let wiggle = effectivelinkwiggle_formulaspec(self.parsed.linkwiggle.as_ref(), flexed);
        Ok((inverse_link, wiggle))
    }

    /// The time stack is prepared once, at the configured baseline. A nonlinear
    /// baseline's shape then moves only the three offset channels, through a
    /// frozen chart, and the outer optimizer selects it together with the
    /// smoothing parameters on the one LAML criterion (#3413).
    fn location_scale(
        self,
        structural_only: bool,
        notes: &mut FitNotes,
    ) -> Result<SurvivalFitRequest<'a>, WorkflowError> {
        let config = self.config;
        let (inverse_link, wiggle) = self.location_scale_link()?;
        let time_build = self.time_basis()?;
        let saved = SavedSurvivalTimeBasis::from_build(&time_build, self.time_anchor);
        let thresholdspec = self.terms(&self.parsed.terms, self.col_map, notes)?;
        let log_sigmaspec = match config.noise_formula.as_deref() {
            Some(noise) => {
                let mut noise = parse_formula(&format!("{} ~ {noise}", self.parsed.response))?;
                apply_secondary_predictor_basis_parsimony(
                    &mut noise.terms,
                    self.data.values.nrows(),
                );
                self.terms(&noise.terms, self.col_map, notes)?
            }
            // A constant log-sigma, which the family carries itself. The mean's
            // terms here would alias the threshold block (#512).
            None => TermCollectionSpec {
                linear_terms: vec![],
                random_effect_terms: vec![],
                smooth_terms: vec![],
                level: Default::default(),
            },
        };
        let threshold_template =
            self.time_margin(config.threshold_time_k, config.threshold_time_degree, "threshold")?;
        let log_sigma_template =
            self.time_margin(config.sigma_time_k, config.sigma_time_degree, "sigma")?;
        let threshold_offset = self.offset(config.offset_column.as_deref())?;
        let log_sigma_offset = self.offset(config.noise_offset_column.as_deref())?;
        let stack = self.time_stack(&self.rows.exit, &time_build, Some(&inverse_link), None)?;
        let target = self.baseline.target;
        let baseline_chart = match target {
            SurvivalBaselineTarget::Linear => None,
            _ => Some(SurvivalLocationScaleBaselineChart::new(
                &self.rows.entry,
                &self.rows.exit,
                &self.baseline,
                &inverse_link,
                &stack.eta_offset_entry,
                &stack.eta_offset_exit,
                &stack.derivative_offset_exit,
            )?),
        };
        let request = SurvivalLocationScaleFitRequest {
            data: self.data.values.view(),
            spec: SurvivalLocationScaleTermSpec {
                derivative_guard: self.derivative_guard(),
                age_entry: self.rows.entry,
                age_exit: self.rows.exit,
                event_target: self.rows.event,
                weights: self.rows.weights,
                inverse_link,
                time_block: stack.time_block(None),
                thresholdspec,
                log_sigmaspec,
                threshold_offset,
                log_sigma_offset,
                threshold_template,
                log_sigma_template,
                timewiggle_block: stack.timewiggle_block,
                linkwiggle_block: None,
                baseline_chart,
                cache_session: None,
                persistent_warm_start_store: config.persistent_warm_start_store.clone(),
                cache_mirror_sessions: Vec::new(),
            },
            wiggle,
            kappa_options: config.spatial_optimization.clone(),
        };
        // The constant-scale fit replaces its time warp with `−log t` on the
        // location channel (#892) and reads none of the time block's offsets, so a
        // target's parameters do not enter its likelihood. Structural validation
        // builds no fit topology, so it skips the check.
        if !structural_only
            && target != SurvivalBaselineTarget::Linear
            && crate::survival::location_scale::survival_location_scale_terms_collapse_time_warp(
                request.data,
                &request.spec,
            )?
        {
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "survival location-scale: baseline_target='{}' has no parameter in this \
                     likelihood. With a constant scale the fit replaces its time warp with \
                     -log t on the location channel and reads no time offset. Drop the target, \
                     or let the scale vary (noise_formula) so a warp is estimated",
                    survival_baseline_targetname(target)
                ),
            });
        }
        Ok((FitRequest::SurvivalLocationScale(request), saved))
    }

    /// The time stack is prepared once. A baseline probe moves only its three
    /// offset channels, never designs, knots, penalties or the feasibility cone.
    fn marginal_slope(
        self,
        notes: &mut FitNotes,
        unidentified: &mut Vec<UnidentifiedScalarTerm>,
    ) -> Result<SurvivalFitRequest<'a>, WorkflowError> {
        const MODEL: &str = "survival marginal-slope";
        let (parsed, config) = (self.parsed, self.config);
        // CTN composition supplies its generated score before materialization.
        let z_column = config.z_column.as_deref().ok_or_else(|| WorkflowError::InvalidConfig {
            reason: "marginal-slope survival materialization requires z_column".to_string(),
        })?;
        let slope = match config.slope_formula.as_deref() {
            Some(slope) => {
                Some(parse_matching_auxiliary_formula(slope, &parsed.response, "slope_formula")?.1)
            }
            None => None,
        };
        if let Some(slope) = slope.as_ref() {
            for (present, term) in [
                (slope.linkspec.is_some(), "link(...)"),
                (slope.timewiggle.is_some(), "timewiggle(...)"),
                (slope.survivalspec.is_some(), "survmodel(...)"),
            ] {
                if present {
                    return Err(WorkflowError::InvalidConfig {
                        reason: format!(
                            "{term} is not supported in slope_formula for the survival marginal-slope family"
                        ),
                    });
                }
            }
        }
        // The score is read by name, and by its alias `z`, which this fit installs
        // below (gam#2432). Neither may be a covariate as well.
        validate_marginal_slope_z_column_exclusion(
            parsed,
            slope.as_ref().unwrap_or(parsed),
            z_column,
            MODEL,
            "slope_formula",
        )?;
        validate_marginal_slope_z_alias_exclusion(parsed, self.col_map, z_column, MODEL)?;
        let (base_link, link_choice) = super::marginal_slope::resolve_marginal_slope_link(
            parsed.linkspec.as_ref(),
            config.link.as_deref(),
            config.flexible_link,
            MODEL,
        )?;
        config.frailty.validate_for_marginal_slope()?;

        let time_build = self.time_basis()?;
        let saved = SavedSurvivalTimeBasis::from_build(&time_build, self.time_anchor);
        let marginalspec = self.surface(
            &parsed.terms,
            z_column,
            "survival marginal-slope marginal formula",
            notes,
            unidentified,
        )?;
        let (z_columns, slopespecs) = match slope.as_ref() {
            Some(slope) => {
                let (mut z_columns, mut specs) = (Vec::new(), Vec::new());
                for surface in marginal_slope_surfaces(slope, z_column)? {
                    specs.push(self.surface(
                        &surface.terms,
                        &surface.z_column,
                        "survival marginal-slope slope_formula",
                        notes,
                        unidentified,
                    )?);
                    z_columns.push(surface.z_column);
                }
                (z_columns, specs)
            }
            // The slope then varies as the marginal does.
            None => (vec![z_column.to_string()], vec![marginalspec.clone()]),
        };
        let mut z = Array2::<f64>::zeros((self.data.values.nrows(), z_columns.len()));
        for (mut column, name) in z.columns_mut().into_iter().zip(&z_columns) {
            let index = resolve_role_col(self.col_map, name, "z")?;
            column.assign(&self.data.values.column(index));
        }
        // A flexible link, however it was asked for, is the main formula's default
        // link deviation, the one `linkwiggle()` gives; an explicit one wins.
        let link_wiggle =
            effectivelinkwiggle_formulaspec(parsed.linkwiggle.as_ref(), link_choice.as_ref());
        let routing = route_marginal_slope_deviation_blocks(
            link_wiggle.as_ref(),
            slope.as_ref().and_then(|slope| slope.linkwiggle.as_ref()),
        )?;
        if routing.link_dev.is_some() {
            notes.inform(
                "survival marginal-slope routes its link deviation (formula-level linkwiggle(...) or a flexible link) into its anchored internal link-deviation block while keeping the probit survival base link".to_string(),
            );
        }
        if routing.score_warp.is_some() {
            notes.inform(
                "survival marginal-slope routes slope_formula linkwiggle(...) into its anchored internal score-warp block while keeping the probit survival base link".to_string(),
            );
        }
        notes.inform(
            if routing.link_dev.is_none() && routing.score_warp.is_none() {
                "survival marginal-slope rigid mode is algebraic closed-form exact"
            } else {
                "survival marginal-slope flexible score/link mode uses calibrated de-nested cubic transport cells with analytic value evaluation and calibrated survival normalization"
            }
            .to_string(),
        );

        let marginal_offset = self.offset(config.offset_column.as_deref())?;
        let slope_offset = self.offset(config.noise_offset_column.as_deref())?;
        let slope_template =
            self.time_margin(config.slope_time_k, config.slope_time_degree, "slope")?;
        let stack = self.time_stack(&self.rows.exit, &time_build, None, None)?;
        let baseline_hyper = match self.baseline.target {
            SurvivalBaselineTarget::Linear => SurvivalMarginalSlopeBaselineHyperSpec::Linear {
                config: self.baseline.clone(),
            },
            _ => SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear {
                chart: SurvivalMarginalSlopeFrozenOffsetChart::new(
                    &self.rows.entry,
                    &self.rows.exit,
                    &self.baseline,
                    &stack.eta_offset_entry,
                    &stack.eta_offset_exit,
                    &stack.derivative_offset_exit,
                )?,
            },
        };
        let request = SurvivalMarginalSlopeFitRequest {
            data: self.data.values.view(),
            spec: SurvivalMarginalSlopeTermSpec {
                derivative_guard: self.derivative_guard(),
                age_entry: self.rows.entry,
                age_exit: self.rows.exit,
                event_target: self.rows.event,
                weights: self.rows.weights,
                z,
                base_link,
                marginalspec,
                marginal_offset,
                frailty: config.frailty.clone(),
                baseline_hyper,
                time_block: stack
                    .time_block(Some(Array1::zeros(stack.time_design_exit.ncols()))),
                timewiggle_block: stack.timewiggle_block,
                slope_template,
                slopespec: slopespecs[0].clone(),
                slopespecs: Some(slopespecs),
                slope_offset,
                score_warp: routing.score_warp,
                link_dev: routing.link_dev,
                latent_z_policy: config.marginal_slope_latent_policy(),
                declared_latent_law: config.declared_latent_law_grid()?,
                score_influence_jacobian: None,
            },
            options: blockwise_fit_options(config),
            kappa_options: config.spatial_optimization.clone(),
        };
        Ok((FitRequest::SurvivalMarginalSlope(request), saved))
    }

    fn latent(self, notes: &mut FitNotes) -> Result<SurvivalFitRequest<'a>, WorkflowError> {
        let config = self.config;
        let loading = latent_hazard_loading(&config.frailty, "workflow latent survival/binary")?;
        let time_build = self.time_basis()?;
        let saved = SavedSurvivalTimeBasis::from_build(&time_build, self.time_anchor);
        let meanspec = self.terms(&self.parsed.terms, self.col_map, notes)?;
        let mean_offset = self.offset(config.offset_column.as_deref())?;
        let stack = self.time_stack(&self.rows.exit, &time_build, None, Some(loading))?;
        let time_block =
            stack.time_block(Some(Array1::from_elem(stack.time_design_exit.ncols(), 1e-4)));
        let data = self.data.values.view();
        let derivative_guard = self.derivative_guard();
        let options = blockwise_fit_options(config);
        let frailty = config.frailty.clone();
        if self.mode == SurvivalLikelihoodMode::LatentBinary {
            let request = LatentBinaryFitRequest {
                data,
                spec: LatentBinaryTermSpec {
                    age_entry: self.rows.entry,
                    age_exit: self.rows.exit,
                    event_target: self.rows.codes,
                    weights: self.rows.weights,
                    derivative_guard,
                    time_block,
                    unloaded_mass_entry: stack.unloaded_mass_entry,
                    unloaded_mass_exit: stack.unloaded_mass_exit,
                    meanspec,
                    mean_offset,
                    baseline_config: self.baseline,
                },
                frailty,
                options,
            };
            return Ok((FitRequest::LatentBinary(request), saved));
        }
        // An interval's right end reads the same basis, on the knots the left end
        // chose, so its exit row is the time design at `R`.
        let right_stack = match self.rows.right.as_ref() {
            Some(right) => {
                let build = self.centred_time_basis(right, frozen_time_basis(&time_build)?)?;
                Some(self.time_stack(right, &build, None, Some(loading))?)
            }
            None => None,
        };
        let event_target = match right_stack {
            Some(_) => self.rows.codes.mapv(|code| {
                if code > 0 { crate::survival::latent::LATENT_SURVIVAL_EVENT_INTERVAL } else { 0 }
            }),
            None => self.rows.codes,
        };
        let (time_design_right, time_offset_right, unloaded_mass_right) = match right_stack {
            Some(right) => (
                Some(right.time_design_exit),
                Some(right.eta_offset_exit),
                right.unloaded_mass_exit,
            ),
            None => (None, None, Array1::zeros(0)),
        };
        let request = LatentSurvivalFitRequest {
            data,
            spec: LatentSurvivalTermSpec {
                age_entry: self.rows.entry,
                age_exit: self.rows.exit,
                event_target,
                weights: self.rows.weights,
                derivative_guard,
                time_block,
                time_design_right,
                age_right: self.rows.right,
                time_offset_right,
                unloaded_mass_entry: stack.unloaded_mass_entry,
                unloaded_mass_exit: stack.unloaded_mass_exit,
                unloaded_mass_right,
                unloaded_hazard_exit: stack.unloaded_hazard_exit,
                meanspec,
                mean_offset,
                baseline_config: self.baseline,
            },
            frailty,
            options,
        };
        Ok((FitRequest::LatentSurvival(request), saved))
    }
}

/// The configuration that rebuilds `build` on its own knots.
fn frozen_time_basis(build: &SurvivalTimeBuildOutput) -> Result<SurvivalTimeBasisConfig, String> {
    resolved_survival_time_basis_config_from_build(
        &build.basisname,
        build.degree,
        build.knots.as_ref(),
        build.keep_cols.as_ref(),
    )
}

/// Build the fit request of a `Surv(...)` or `SurvInterval(...)` response: read the
/// rows, choose the likelihood, refuse what it does not read, then let it build its
/// own predictors and time stack.
pub(crate) fn materialize_survival<'a>(
    parsed: &ParsedFormula,
    data: &'a Dataset,
    col_map: &HashMap<String, usize>,
    config: &FitConfig,
    entry_col: Option<&str>,
    exit_col: &str,
    event_col: &str,
    interval_right_col: Option<&str>,
    structural_only: bool,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    let rows = SurvivalRows::read(
        data,
        col_map,
        config,
        entry_col,
        exit_col,
        event_col,
        interval_right_col,
    )?;
    let mode = resolve_survival_mode(parsed, config)?;
    let cause_count =
        crate::survival::cause_count_from_event_codes(rows.codes.view()).into_workflow_result()?;
    let interval = rows.right.is_some();
    refuse_what_the_likelihood_does_not_read(parsed, config, mode, interval, cause_count)?;
    rows.require_events(mode, cause_count)?;

    let baseline = initial_survival_baseline_config_for_fit(
        match mode {
            SurvivalLikelihoodMode::Weibull => "linear",
            _ => &config.baseline_target,
        },
        config.baseline_scale,
        config.baseline_shape,
        config.baseline_rate,
        config.baseline_makeham,
        &rows.exit,
    )?;
    refuse_unread_baseline_settings(parsed, config, mode, &baseline)?;
    if baseline.target == SurvivalBaselineTarget::Linear {
        let latent =
            matches!(mode, SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary);
        if latent {
            return Err("latent hazard-window families require a non-linear scalar baseline target; \
                 use baseline_target weibull, gompertz, or gompertz-makeham"
                .into());
        }
        if parsed.timewiggle.is_some() {
            return Err("timewiggle requires a non-linear scalar survival baseline target; \
                 use baseline_target weibull, gompertz, or gompertz-makeham"
                .into());
        }
    }
    // The one anchor rule, shared with every other front end (#751, #1790, #2631).
    let time_anchor = resolve_survival_time_anchor_for_mode(
        mode,
        &rows.entry,
        &rows.exit,
        config.survival_time_anchor,
    )?;
    let model = SurvivalModel {
        parsed,
        data,
        col_map,
        config,
        mode,
        rows,
        baseline,
        time_anchor,
    };
    let mut inference_notes = FitNotes::default();
    let mut unidentified_scalar_terms = Vec::new();
    let (request, time_basis) = match mode {
        SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull => {
            model.transformation(&mut inference_notes)?
        }
        SurvivalLikelihoodMode::LocationScale => {
            model.location_scale(structural_only, &mut inference_notes)?
        }
        SurvivalLikelihoodMode::MarginalSlope => {
            model.marginal_slope(&mut inference_notes, &mut unidentified_scalar_terms)?
        }
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => {
            model.latent(&mut inference_notes)?
        }
    };
    Ok(MaterializedModel {
        request,
        inference_notes,
        unidentified_scalar_terms,
        survival_time_basis: Some(time_basis),
    })
}

#[cfg(test)]
mod survival_only_setting_routing_tests {
    //! A survival setting the selected fit does not read is refused by the
    //! library, the one place every front end reaches, rather than dropped.
    use super::*;
    use gam_data::load_dataset_projected;
    use std::fs;
    use tempfile::tempdir;

    /// `t` a positive exit time, `e` a {0,1} event, `y` a continuous response,
    /// `x` a covariate.
    fn dataset() -> Dataset {
        let td = tempdir().expect("tempdir");
        let path = td.path().join("survival_only_settings.csv");
        fs::write(
            &path,
            "t,e,y,x\n\
             0.4,1,0.3,-0.9\n\
             0.7,0,-0.2,-0.6\n\
             0.9,1,1.1,-0.3\n\
             1.2,1,0.7,-0.1\n\
             1.5,0,-0.5,0.2\n\
             1.8,1,0.2,0.4\n\
             2.2,0,1.4,0.6\n\
             2.6,1,-0.9,0.8\n\
             3.1,1,0.5,0.9\n\
             3.7,0,0.0,-0.4\n\
             4.2,1,0.8,0.1\n\
             4.8,0,-0.3,-0.7\n",
        )
        .expect("write survival-only settings csv");
        let columns = ["t", "e", "y", "x"].map(str::to_string);
        load_dataset_projected(&path, &columns).expect("load survival-only settings dataset")
    }

    fn refusal(formula: &str, config: FitConfig) -> String {
        match materialize(formula, &dataset(), &config) {
            Ok(_) => panic!("`{formula}` with {config:?} must be refused"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn survival_only_settings_on_a_non_survival_response_are_refused() {
        let cases = [
            (
                "baseline_scale, baseline_target are read only",
                FitConfig {
                    baseline_target: "weibull".to_string(),
                    baseline_scale: Some(2.0),
                    ..FitConfig::default()
                },
            ),
            (
                "time_basis is read only",
                FitConfig {
                    time_basis: "bspline".to_string(),
                    ..FitConfig::default()
                },
            ),
            (
                "time_num_internal_knots is read only",
                FitConfig {
                    time_num_internal_knots: 5,
                    ..FitConfig::default()
                },
            ),
            (
                "threshold_time_k, sigma_time_k are read only",
                FitConfig {
                    threshold_time_k: Some(4),
                    sigma_time_k: Some(4),
                    ..FitConfig::default()
                },
            ),
            (
                "slope_time_k is read only",
                FitConfig {
                    slope_time_k: Some(3),
                    ..FitConfig::default()
                },
            ),
        ];
        for (expected, config) in cases {
            let message = refusal("y ~ x", config);
            assert!(
                message.contains(expected) && message.contains("require a Surv(...) response"),
                "expected `{expected}`, got: {message}"
            );
        }
        materialize("y ~ x", &dataset(), &FitConfig::default())
            .unwrap_or_else(|error| panic!("an ordinary GAM must still materialize: {error}"));
    }

    #[test]
    fn a_time_margin_outside_the_location_scale_likelihood_is_refused() {
        let message = refusal(
            "Surv(t, e) ~ x",
            FitConfig {
                threshold_time_k: Some(4),
                ..FitConfig::default()
            },
        );
        assert!(
            message.contains("threshold_time_k applies to the survival location-scale likelihood")
                && message.contains("'transformation'"),
            "{message}"
        );
        let message = refusal(
            "Surv(t, e) ~ x",
            FitConfig {
                survival_likelihood: Some("weibull".to_string()),
                sigma_time_k: Some(4),
                ..FitConfig::default()
            },
        );
        assert!(
            message.contains("sigma_time_k applies to the survival location-scale likelihood")
                && message.contains("'weibull'"),
            "{message}"
        );
    }

    #[test]
    fn a_noise_offset_outside_location_scale_and_marginal_slope_is_refused() {
        for likelihood in [None, Some("weibull"), Some("latent"), Some("latent-binary")] {
            let message = refusal(
                "Surv(t, e) ~ x",
                FitConfig {
                    survival_likelihood: likelihood.map(str::to_string),
                    noise_offset_column: Some("x".to_string()),
                    ..FitConfig::default()
                },
            );
            assert!(
                message.contains(
                    "noise_offset_column is supported only for survival location-scale or marginal-slope"
                ),
                "{likelihood:?}: {message}"
            );
        }
    }
}
