use super::*;
use gam_problem::FailureCategory;

/// Request-specific inputs to the canonical standard-fit `FitOptions`.
///
/// These vary per call. The settings that decide how the outer optimization behaves
/// belong to [`canonical_standard_fit_options`] alone, so every front end fits the
/// same model the same way (#1196).
#[derive(Default)]
pub struct StandardFitOptionsInputs {
    pub latent_cloglog: Option<LatentCLogLogState>,
    pub mixture_link: Option<MixtureLinkSpec>,
    pub optimize_mixture: bool,
    pub sas_link: Option<SasLinkSpec>,
    pub optimize_sas: bool,
    pub linear_constraints: Option<gam_solve::pirls::LinearInequalityConstraints>,
    pub firth_bias_reduction: bool,
}

/// The single source of truth for standard-fit `FitOptions` *policy*.
///
/// Every standard request is built through it, so a policy field is set here and
/// nowhere else (#1196).
pub fn canonical_standard_fit_options(
    config: &FitConfig,
    inputs: StandardFitOptionsInputs,
) -> FitOptions {
    FitOptions {
        resource_policy: resolved_resource_policy(
            config,
            gam_runtime::resource::ProblemHints::default(),
        ),
        latent_cloglog: inputs.latent_cloglog,
        mixture_link: inputs.mixture_link,
        optimize_mixture: inputs.optimize_mixture,
        sas_link: inputs.sas_link,
        optimize_sas: inputs.optimize_sas,
        // Posterior covariance is always computed so `predict --uncertainty`
        // works for every family (the `COV_MAX_P` diagonal fallback caps cost).
        compute_inference: true,
        // Formula/CLI fits are the interactive/default path: keep coefficient
        // covariance and the analytic first-order smoothing correction, which
        // the returned fit needs. The rho-posterior adequacy diagnostic (Tier-0
        // PSIS over dozens of refits, and its Tier-1/Tier-2 escalations) has no
        // reader on this path, so the fit publishes
        // `NotComputed(InferenceNotRequested)` and spends no criterion
        // evaluation on it (#3010); lower-level callers that read it request it
        // (`skip_rho_posterior_inference: false`).
        skip_rho_posterior_inference: true,
        // The count for the loops that still take one: the negative-binomial
        // alternation, the expectile LAWS iterations, the bounded-effect
        // custom-family search and the latent-coordinate joint search. Each
        // refuses with a typed error when it runs out without its certificate.
        // The standard REML/LAML search takes no count (#2817).
        max_iter: 200,
        // Outer REML/LAML smoothing-selection tolerance. `1e-10` (effective
        // projected-gradient threshold ≈ 1e-7) resolves λ̂ to optimiser
        // precision and restores the `w=c ⇔ c-fold replication` invariance in
        // smoothing selection (gam#893).
        tol: 1e-10,
        nullspace_dims: vec![],
        linear_constraints: inputs.linear_constraints,
        firth_bias_reduction: inputs.firth_bias_reduction,
        rho_prior: Default::default(),
        // Explicit opt-in only. Clones share the same lazy/opened store handle;
        // no formula fit consults ambient process state.
        persistent_warm_start_store: config.persistent_warm_start_store.clone(),
        start_log_strengths: None,
    }
}

/// A fit failure raised in this module under the category it belongs to.
pub(super) fn raised_fit_failure(category: FailureCategory, reason: impl Into<String>) -> WorkflowError {
    WorkflowError::Fit(FitFailure::raised(category, reason))
}

/// The REML fit of a standard request whose exact Gaussian boundary
/// (`try_deterministic_gaussian_standard_fit`) has already been refused. That
/// certificate builds its own dense design and normal equations, so a caller
/// that already ran it hands the request here rather than back through
/// [`fit_model`], which would build and refuse it a second time. Like
/// [`fit_model`], it runs on the process worker pool.
///
/// `realized_design` is the design that certificate realized, when it built one;
/// the REML fit starts from it instead of realizing the same design again.
pub(super) fn fit_standard_past_exact_gaussian_boundary(
    request: StandardFitRequest<'_>,
    realized_design: Option<TermCollectionDesign>,
) -> Result<StandardFitResult, WorkflowError> {
    gam_runtime::parallel::install(move || {
        fit_standard_model(request, realized_design)
            .map_err(|failure| WorkflowError::from(failure.ending_the_fit()))
    })
}

/// Fit a materialized request on the process worker pool
/// ([`gam_runtime::parallel::install`]), so every parallel operation of the fit
/// runs on the pool that belongs to this process.
pub fn fit_model(request: FitRequest<'_>) -> Result<FitResult, WorkflowError> {
    gam_runtime::parallel::install(move || fit_model_on_pool(request))
}

fn fit_model_on_pool(request: FitRequest<'_>) -> Result<FitResult, WorkflowError> {
    // A request built by hand has not been through `materialize`.
    refuse_unread_term_constraints(&request)?;
    // The solver's `FitFailure` keeps its category (#2937). One that ended holding an
    // uncertified inner solve is named here, where no outer search is left to step
    // away from it (#2943).
    let wrap_solver_err =
        |failure: FitFailure| -> WorkflowError { WorkflowError::from(failure.ending_the_fit()) };
    match request {
        FitRequest::Standard(request) => match try_deterministic_gaussian_standard_fit(&request)? {
            GaussianStandardRoute::Exact(fitted) => Ok(FitResult::Standard(fitted)),
            GaussianStandardRoute::Iterative(design) => {
                fit_standard_past_exact_gaussian_boundary(request, design).map(FitResult::Standard)
            }
        },
        FitRequest::GaussianLocationScale(request) => fit_gaussian_location_scale_model(request)
            .map(FitResult::GaussianLocationScale)
            .map_err(wrap_solver_err),
        FitRequest::BinomialLocationScale(request) => fit_binomial_location_scale_model(request)
            .map(FitResult::BinomialLocationScale)
            .map_err(wrap_solver_err),
        FitRequest::DispersionLocationScale(request) => {
            fit_dispersion_location_scale_model(request)
                .map(FitResult::DispersionLocationScale)
                .map_err(wrap_solver_err)
        }
        FitRequest::SurvivalLocationScale(request) => fit_survival_location_scale_model(request)
            .map(FitResult::SurvivalLocationScale)
            .map_err(wrap_solver_err),
        FitRequest::SurvivalTransformation(request) => fit_survival_transformation_model(request)
            .map(FitResult::SurvivalTransformation)
            .map_err(wrap_solver_err),
        FitRequest::BernoulliMarginalSlope(request) => fit_bernoulli_marginal_slope_model(request)
            .map(FitResult::BernoulliMarginalSlope)
            .map_err(wrap_solver_err),
        FitRequest::SurvivalMarginalSlope(request) => fit_survival_marginal_slope_model(request)
            .map(FitResult::SurvivalMarginalSlope)
            .map_err(wrap_solver_err),
        FitRequest::LatentSurvival(request) => fit_latent_survival_model(request)
            .map(FitResult::LatentSurvival)
            .map_err(wrap_solver_err),
        FitRequest::LatentBinary(request) => fit_latent_binary_model(request)
            .map(FitResult::LatentBinary)
            .map_err(wrap_solver_err),
        FitRequest::TransformationNormal(request) => fit_transformation_normal_model(request)
            .map(FitResult::TransformationNormal)
            .map_err(wrap_solver_err),
    }
}

/// Resolve the [`gam_runtime::resource::ResourcePolicy`] backing term construction
/// for a given [`FitConfig`] + dataset.
///
/// The caller's policy when there is one, else
/// [`gam_runtime::resource::ResourcePolicy::for_problem`].
pub(crate) fn resolved_resource_policy(
    config: &FitConfig,
    hints: gam_runtime::resource::ProblemHints,
) -> gam_runtime::resource::ResourcePolicy {
    if let Some(p) = config.resource_policy.clone() {
        return p;
    }
    gam_runtime::resource::ResourcePolicy::for_problem(hints)
}

/// The training table with every zero-weight row removed.
///
/// A prior weight of zero removes the row from the likelihood, and it must
/// remove it from everything else the fit derives from the rows as well —
/// knots, covariate ranges, identifiability constraints, standardization,
/// factor levels, column kinds — so that weight zero is exactly row deletion.
/// Every fitting entry point runs its data through this one seam. The table
/// is borrowed unchanged when no weight column is configured or no weight is
/// exactly zero; rows with a missing or negative weight are kept so the weight
/// validator still reports them.
pub fn drop_zero_weight_rows<'a>(
    data: &'a Dataset,
    config: &FitConfig,
) -> Result<std::borrow::Cow<'a, Dataset>, WorkflowError> {
    use std::borrow::Cow;
    let Some(name) = config.weight_column.as_deref().map(str::trim) else {
        return Ok(Cow::Borrowed(data));
    };
    let Some(column) = data.headers.iter().position(|header| header == name) else {
        return Ok(Cow::Borrowed(data));
    };
    let weights = data.values.column(column);
    let keep: Vec<usize> = (0..weights.len())
        .filter(|&row| weights[row] != 0.0)
        .collect();
    if keep.len() == weights.len() {
        return Ok(Cow::Borrowed(data));
    }
    if keep.is_empty() {
        return Err(no_positive_weight_error(name, weights.len()));
    }
    data.select_rows(&keep)
        .map(Cow::Owned)
        .map_err(|error| WorkflowError::InvalidConfig {
            reason: error.to_string(),
        })
}

/// Parse a formula, resolve it against a dataset, and produce a ready-to-fit `FitRequest`.
pub(crate) fn family_requests_transformation_normal(family: Option<&str>) -> bool {
    family.is_some_and(|name| name.trim().eq_ignore_ascii_case("transformation-normal"))
}

/// Refuse the settings only the standard route reads. A `noise_formula` models the
/// negative-binomial size, so a fixed one is as unread there as in the other fits.
fn refuse_unread_settings(config: &FitConfig, model: &str) -> Result<(), WorkflowError> {
    let unread = if config.firth {
        "firth"
    } else if config.negative_binomial_theta.is_some() {
        "negative_binomial_theta"
    } else {
        return Ok(());
    };
    Err(WorkflowError::InvalidConfig {
        reason: format!("{unread} is not supported for {model}; that fit does not read it"),
    })
}

/// Refuse a family that belongs to the other kind of response. A `Surv(...)`
/// response selects the survival fit, which reads no family.
pub(super) fn refuse_family_of_the_other_response(
    config: &FitConfig,
    survival: bool,
) -> Result<(), WorkflowError> {
    let Some(family) = config.family.as_deref() else {
        return Ok(());
    };
    let names_survival = family.trim().eq_ignore_ascii_case("royston-parmar");
    if names_survival == survival {
        return Ok(());
    }
    Err(WorkflowError::InvalidConfig {
        reason: if survival {
            format!(
                "family `{family}` conflicts with a Surv(...) response; choose the survival \
                 model with survival_likelihood"
            )
        } else {
            format!("family `{family}` requires a Surv(entry, exit, event) response")
        },
    })
}

/// Build the design/request geometry for a formula against a dataset. This is the
/// FIT path: for survival location-scale / latent modes it resolves the baseline
/// θ via a real inner fit. Use [`materialize_structural`] for formula validation,
/// which must not fit.
pub fn materialize<'a>(
    formula: &str,
    data: &'a Dataset,
    config: &FitConfig,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    if config.ctn_stage1.is_some() || config.frozen_ctn.is_some() {
        return Err(WorkflowError::InvalidConfig {
            reason: "CTN composition requires fit_from_formula or fit_formula_to_payload".into(),
        });
    }
    let config = resolved(config)?;
    gam_runtime::parallel::install(|| materialize_resolved(formula, data, &config, false))
}

/// Structural-only materialization for `validate_formula`: builds the same
/// request geometry/metadata but skips every inner fit (notably the survival
/// baseline-θ resolution), honoring validation's "without fitting" contract.
pub fn materialize_structural<'a>(
    formula: &str,
    data: &'a Dataset,
    config: &FitConfig,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    let config = resolved(config)?;
    gam_runtime::parallel::install(|| materialize_resolved(formula, data, &config, true))
}

/// The normalized, validated configuration ([`FitConfig::resolve`]).
pub(super) fn resolved(config: &FitConfig) -> Result<FitConfig, WorkflowError> {
    config
        .clone()
        .resolve()
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
}

/// Materialize under a configuration that is already [`resolved`].
pub(super) fn materialize_resolved<'a>(
    formula: &str,
    data: &'a Dataset,
    config: &FitConfig,
    structural_only: bool,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    if config.gpu_policy == gam_gpu::GpuPolicy::Required {
        gam_gpu::device_runtime::GpuRuntime::require().map_err(|error| {
            WorkflowError::InvalidConfig { reason: error.to_string() }
        })?;
    }
    gam_gpu::configure_global_policy(config.gpu_policy);
    let parsed = parse_formula(formula)?;
    check_smooths(&parsed, config)?;
    data.validate_fit_boundary(&fit_required_columns(&parsed, config)?)?;
    let col_map = data.column_map();
    let family_transformation_normal =
        family_requests_transformation_normal(config.family.as_deref());
    let transformation_normal_config;
    let effective_config = if family_transformation_normal && !config.transformation_normal {
        // The family name is another spelling of `transformation_normal=true`.
        transformation_normal_config = FitConfig {
            transformation_normal: true,
            ..config.clone()
        };
        &transformation_normal_config
    } else {
        config
    };

    let materialized = if let Some((left_col, right_col, event_col)) =
        parse_surv_interval_response(&parsed.response)?
    {
        if effective_config.transformation_normal {
            return Err(WorkflowError::TransformationNormalConflict {
                conflict: TransformationNormalConflict::SurvIntervalResponse,
            });
        }
        refuse_family_of_the_other_response(effective_config, true)?;
        refuse_unread_settings(effective_config, "survival models")?;
        // Interval censoring `T ∈ (L, R]` is only defined for the latent
        // hazard-window survival likelihood, whose kernel carries the
        // `log[S(L) − S(R)]` interval contribution. Route the left boundary `L`
        // through the standard exit channel and the right boundary `R` through
        // the dedicated interval-right channel; `event_col` distinguishes
        // bracketed (interval) rows from right-censored rows beyond the last
        // inspection (which carry an infinite/sentinel `R`).
        materialize_survival(
            &parsed,
            data,
            &col_map,
            effective_config,
            None,
            &left_col,
            &event_col,
            Some(&right_col),
            structural_only,
        )
    } else if let Some((entry_col, exit_col, event_col)) = parse_surv_response(&parsed.response)? {
        if effective_config.transformation_normal {
            return Err(WorkflowError::TransformationNormalConflict {
                conflict: TransformationNormalConflict::SurvResponse,
            });
        }
        refuse_family_of_the_other_response(effective_config, true)?;
        refuse_unread_settings(effective_config, "survival models")?;
        if !effective_config.residual_columns.is_empty() {
            return Err(WorkflowError::InvalidConfig {
                reason: "residual_columns is a Bernoulli marginal-slope block (gam#2924); the \
                         survival marginal-slope family takes it once gam#2923 lands"
                    .to_string(),
            });
        }
        materialize_survival(
            &parsed,
            data,
            &col_map,
            effective_config,
            entry_col.as_deref(),
            &exit_col,
            &event_col,
            None,
            structural_only,
        )
    } else {
        // Only `materialize_survival` reads these terms and settings (#371, #1767).
        reject_survival_only_terms_for_nonsurvival(&parsed)?;
        reject_survival_only_config_for_nonsurvival(effective_config)?;
        refuse_family_of_the_other_response(effective_config, false)?;
        if effective_config.transformation_normal {
            reject_marginal_slope_controls_for_transformation_normal(effective_config)?;
            if effective_config.noise_formula.is_some() {
                return Err(WorkflowError::TransformationNormalConflict {
                    conflict: TransformationNormalConflict::NoiseFormula,
                });
            }
            refuse_unread_settings(effective_config, "the transformation-normal family")?;
            // The transformation-normal fit has its own likelihood and reads no
            // other family, so `transformation_normal=true` beside another family
            // is a conflict, not a family to drop.
            if let Some(family) = effective_config.family.as_deref()
                && !family_requests_transformation_normal(Some(family))
            {
                return Err(WorkflowError::InvalidConfig {
                    reason: format!(
                        "transformation_normal conflicts with family `{family}`; the \
                         transformation-normal fit reads no other family"
                    ),
                });
            }
            materialize_transformation_normal(&parsed, data, &col_map, effective_config)
        } else if requests_bernoulli_marginal_slope(effective_config) {
            refuse_unread_settings(effective_config, "marginal-slope fits")?;
            if let Some(family) = effective_config.family.as_deref()
                && !names_bernoulli_marginal_slope(family)
            {
                return Err(WorkflowError::InvalidConfig {
                    reason: format!(
                        "family `{family}` conflicts with slope_formula, z_column or ctn_stage1: \
                         they select the Bernoulli marginal-slope fit, which reads no other \
                         family. Choose its link in the formula"
                    ),
                });
            }
            materialize_bernoulli_marginal_slope(&parsed, data, &col_map, effective_config)
        } else if effective_config.noise_formula.is_some() {
            refuse_unread_settings(effective_config, "noise_formula location-scale fits")?;
            materialize_location_scale(&parsed, data, &col_map, effective_config)
        } else {
            materialize_standard(&parsed, data, &col_map, effective_config)
        }
    }?;
    refuse_unread_term_constraints(&materialized.request)?;
    Ok(materialized)
}

/// Refuse a constrained term in a model whose solver does not read term
/// constraints. Only the standard fit does; every other family would fit the
/// coefficient as if it were free.
fn refuse_unread_term_constraints(request: &FitRequest<'_>) -> Result<(), WorkflowError> {
    let (model, specs) = match request {
        FitRequest::Standard(request) if request.wiggle.is_none() => return Ok(()),
        FitRequest::Standard(request) => ("a link-wiggle fit", vec![&request.spec]),
        FitRequest::GaussianLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.meanspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::BinomialLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.thresholdspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::DispersionLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.meanspec, &request.spec.log_dispspec],
        ),
        FitRequest::BernoulliMarginalSlope(request) => (
            "a marginal-slope fit",
            vec![&request.spec.marginalspec, &request.spec.slopespec],
        ),
        FitRequest::TransformationNormal(request) => {
            ("a transformation-normal fit", vec![&request.covariate_spec])
        }
        FitRequest::SurvivalTransformation(request) => {
            ("a survival fit", vec![&request.spec.covariate_spec])
        }
        FitRequest::SurvivalLocationScale(request) => (
            "a survival fit",
            vec![&request.spec.thresholdspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::SurvivalMarginalSlope(request) => {
            let mut specs = vec![&request.spec.marginalspec, &request.spec.slopespec];
            specs.extend(request.spec.slopespecs.iter().flatten());
            ("a survival fit", specs)
        }
        FitRequest::LatentSurvival(request) => ("a survival fit", vec![&request.spec.meanspec]),
        FitRequest::LatentBinary(request) => {
            ("a latent-binary fit", vec![&request.spec.meanspec])
        }
    };
    TermCollectionSpec::refuse_constrained_terms(model, specs)
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
}

#[cfg(test)]
mod unread_firth_and_family_refusal_tests {
    //! A setting the selected fit does not read is refused by the library, the
    //! one place every front end reaches, rather than dropped for a fit without it.
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use ndarray::Array2;

    /// `t` a positive exit time, `e` a {0,1} event, `y` a continuous response,
    /// `x` a covariate.
    fn dataset() -> Dataset {
        let names = ["t", "e", "y", "x"];
        let kinds = [
            ColumnKindTag::Continuous,
            ColumnKindTag::Binary,
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
        ];
        let t = [1.2, 2.5, 0.8, 3.1, 1.9, 2.2, 4.0, 0.6, 2.8, 1.4];
        let e = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let y = [0.3, -0.2, 1.1, 0.7, -0.5, 0.2, 1.4, -0.9, 0.5, 0.0];
        let x = [-1.0, -0.7, -0.4, -0.2, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0];
        let values = Array2::from_shape_fn((t.len(), 4), |(i, j)| [t[i], e[i], y[i], x[i]][j]);
        Dataset {
            headers: names.iter().map(|n| n.to_string()).collect(),
            values,
            schema: DataSchema {
                columns: names
                    .iter()
                    .zip(kinds)
                    .map(|(name, kind)| SchemaColumn {
                        name: name.to_string(),
                        kind,
                        levels: vec![],
                    })
                    .collect(),
            },
            column_kinds: kinds.to_vec(),
        }
    }

    fn refusal(formula: &str, config: FitConfig) -> String {
        match materialize(formula, &dataset(), &config) {
            Ok(_) => panic!("`{formula}` with {config:?} must be refused"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn settings_only_the_standard_fit_reads_are_refused_elsewhere() {
        let named = |family: &str| FitConfig {
            family: Some(family.to_string()),
            ..FitConfig::default()
        };
        let noise = |family: &str| FitConfig {
            noise_formula: Some("1".to_string()),
            ..named(family)
        };
        let transformation = FitConfig {
            transformation_normal: true,
            ..FitConfig::default()
        };
        let slope = FitConfig {
            z_column: Some("y".to_string()),
            slope_formula: Some("1".to_string()),
            ..FitConfig::default()
        };
        let cases = [
            ("y ~ x", transformation, "the transformation-normal family"),
            ("y ~ x", named("transformation-normal"), "the transformation-normal family"),
            ("y ~ x", noise("gaussian"), "noise_formula location-scale fits"),
            ("t ~ x", noise("negative-binomial"), "noise_formula location-scale fits"),
            ("e ~ x", slope, "marginal-slope fits"),
            ("Surv(t, e) ~ x", FitConfig::default(), "survival models"),
        ];
        for (formula, config, model) in cases {
            let firth = FitConfig {
                firth: true,
                ..config.clone()
            };
            let theta = FitConfig {
                negative_binomial_theta: Some(2.0),
                ..config
            };
            for (setting, config) in [("firth", firth), ("negative_binomial_theta", theta)] {
                let message = refusal(formula, config);
                let expected = format!("{setting} is not supported for {model}");
                assert!(
                    message.contains(&expected),
                    "`{formula}`: expected `{expected}`, got: {message}"
                );
            }
        }
    }

    #[test]
    fn transformation_normal_beside_another_family_is_refused() {
        let message = refusal(
            "y ~ x",
            FitConfig {
                transformation_normal: true,
                family: Some("poisson".to_string()),
                ..FitConfig::default()
            },
        );
        assert!(
            message.contains("transformation_normal conflicts with family `poisson`"),
            "got: {message}"
        );
    }

    #[test]
    fn another_family_beside_marginal_slope_settings_is_refused() {
        let config = |family: Option<&str>| FitConfig {
            family: family.map(str::to_string),
            z_column: Some("y".to_string()),
            slope_formula: Some("1".to_string()),
            ..FitConfig::default()
        };
        let message = refusal("e ~ x", config(Some("gaussian")));
        assert!(message.contains("family `gaussian` conflicts with slope_formula"), "{message}");
        let data = dataset();
        for family in [None, Some("auto"), Some("Bernoulli-Marginal-Slope")] {
            let fitted = materialize("e ~ x", &data, &config(family))
                .unwrap_or_else(|error| panic!("{family:?} names this fit: {error}"));
            assert!(matches!(fitted.request, FitRequest::BernoulliMarginalSlope(_)));
        }
    }

    #[test]
    fn settings_a_multinomial_fit_does_not_read_are_refused() {
        let refused = |formula: &str, config: FitConfig| {
            let data = dataset();
            let request = crate::multinomial::MultinomialFitRequest::new(&data, formula, &config);
            match crate::multinomial::fit_penalized_multinomial_formula(&request) {
                Ok(_) => panic!("`{formula}` with {config:?} must be refused"),
                Err(error) => error.to_string(),
            }
        };
        let weibull = FitConfig {
            survival_likelihood: Some("weibull".to_string()),
            ..FitConfig::default()
        };
        let message = refused("y ~ x", weibull);
        assert!(message.contains("survival_likelihood"), "{message}");
        let message = refused("y ~ x + timewiggle(internal_knots=4)", FitConfig::default());
        assert!(message.contains("timewiggle(...)"), "{message}");
        let theta = FitConfig {
            negative_binomial_theta: Some(2.0),
            ..FitConfig::default()
        };
        let message = refused("y ~ x", theta);
        assert!(message.contains("negative_binomial_theta requires"), "{message}");
        let prior = FitConfig {
            penalty_block_gamma_priors: vec![("x".to_string(), 2.0, 1.0)],
            ..FitConfig::default()
        };
        let message = refused("y ~ x", prior);
        let expected = "precision_hyperpriors is not supported for the multinomial family";
        assert!(message.contains(expected), "{message}");
        let message = refused("y ~ nonnegative(x)", FitConfig::default());
        assert!(message.contains("a multinomial fit does not support constrained"), "{message}");
    }

    #[test]
    fn an_expectile_of_a_survival_response_is_refused_by_its_own_name() {
        let config = FitConfig {
            family: Some("expectile(0.2)".to_string()),
            ..FitConfig::default()
        };
        let message = match crate::fit_orchestration::fit_from_formula(
            "Surv(t, e) ~ x",
            &dataset(),
            &config,
        ) {
            Ok(_) => panic!("an expectile fit reads no Surv(...) response"),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("family `expectile(0.2)` conflicts with a Surv"), "{message}");
    }

    #[test]
    fn a_family_of_the_other_response_is_refused() {
        let config = |family: &str| FitConfig {
            family: Some(family.to_string()),
            ..FitConfig::default()
        };
        for family in ["gaussian", "bernoulli-marginal-slope"] {
            let message = refusal("Surv(t, e) ~ x", config(family));
            assert!(message.contains("conflicts with a Surv(...) response"), "{message}");
        }
        for family in ["royston-parmar", "survival"] {
            let message = refusal("y ~ x", config(family));
            assert!(message.contains("requires a Surv(entry, exit, event)"), "{message}");
            materialize("Surv(t, e) ~ x", &dataset(), &config(family))
                .unwrap_or_else(|error| panic!("{family} names the survival fit: {error}"));
        }
    }

    #[test]
    fn the_routes_that_read_their_settings_still_materialize() {
        let data = dataset();
        let tn = materialize(
            "y ~ x",
            &data,
            &FitConfig {
                transformation_normal: true,
                family: Some("transformation-normal".to_string()),
                ..FitConfig::default()
            },
        )
        .expect("transformation_normal=true with its own family name");
        assert!(matches!(tn.request, FitRequest::TransformationNormal(_)));
        let firth = materialize(
            "e ~ x",
            &data,
            &FitConfig {
                family: Some("binomial".to_string()),
                firth: true,
                ..FitConfig::default()
            },
        )
        .expect("the standard binomial route reads firth");
        assert!(matches!(firth.request, FitRequest::Standard(_)));
    }
}

#[cfg(test)]
mod required_device_tests {
    use super::*;
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;

    /// `gpu="required"` on a host without a device is refused before anything is
    /// fitted, on every route.
    #[test]
    fn a_required_device_that_is_absent_refuses_the_fit() {
        use gam_gpu::{GpuPolicy, device_runtime::GpuRuntime};
        let headers = ["x", "y"].map(String::from).to_vec();
        let rows = (0..60)
            .map(|i| StringRecord::from(vec![i.to_string(), (i * 37 % 11).to_string()]))
            .collect();
        let data = encode_recordswith_inferred_schema(headers, rows).expect("encode");
        if GpuRuntime::resolve(GpuPolicy::Auto).expect("device probe").is_none() {
            let config = FitConfig { gpu_policy: GpuPolicy::Required, ..FitConfig::default() };
            let refusal = materialize("y ~ s(x)", &data, &config).err().expect("no device");
            assert!(matches!(refusal, WorkflowError::InvalidConfig { .. }), "{refusal}");
            assert_eq!(gam_gpu::global_policy(), GpuPolicy::Auto);
        }
    }
}
