use super::*;
use crate::survival::lognormal_kernel::FrailtyScale;

pub(crate) fn materialize_standard<'a>(
    parsed: &ParsedFormula,
    data: &'a Dataset,
    col_map: &HashMap<String, usize>,
    config: &FitConfig,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    if config.noise_offset_column.is_some() {
        return Err(
            "noise_offset_column requires a location-scale model with noise_formula"
                .to_string()
                .into(),
        );
    }
    // The standard REML search does not take a warm start (gam#3002).
    if config.warm_start.is_some() {
        return Err(WorkflowError::WarmStartRefused {
            refusal: WarmStartRefusal::NoSearchTakesIt {
                route: "a standard GAM fit",
            },
        });
    }
    let mut inference_notes = FitNotes::default();
    let ResponseModel {
        y,
        weights,
        family,
        link_choice,
        linkwiggle,
    } = resolve_response_model(parsed, data, col_map, config, &mut inference_notes)?;

    let latent_prepared = prepare_standard_latent_coord(parsed, data, y.view(), config)?;
    let (latent_dataset, latent_parsed, mut latent_coord) = match latent_prepared {
        Some((dataset, parsed, coord)) => (Some(dataset), Some(parsed), Some(coord)),
        None => (None, None, None),
    };
    let term_data = latent_dataset.as_ref().unwrap_or(data);
    let term_parsed = latent_parsed.as_ref().unwrap_or(parsed);
    let term_col_map = term_data.column_map();

    let policy = resolved_resource_policy(config, gam_runtime::resource::ProblemHints::default());
    // A row's weight counts that many observations only where the family reads
    // weights as frequencies; otherwise each positive-weight row counts once.
    let observations = if family.prior_weights_are_frequencies() {
        weights.clone()
    } else {
        weights.mapv(|w| if w > 0.0 { 1.0 } else { 0.0 })
    };
    let spec = build_termspec_with_geometry_and_overrides(
        &term_parsed.terms,
        term_data,
        &term_col_map,
        &mut inference_notes,
        config.scale_dimensions,
        config.smooth_overrides.as_ref(),
        config
            .adaptive_resolution
            .as_deref()
            .map(|resolutions| AdaptivePlan {
                resolutions,
                observations: observations.view(),
            }),
    )?;

    if let Some(coord) = latent_coord.as_mut() {
        let resolved_idx = spec
            .smooth_terms
            .iter()
            .position(|term| {
                smooth_basis_feature_cols_for_latent(&term.basis)
                    .is_some_and(|cols| cols == coord.feature_cols)
            })
            .ok_or_else(|| {
                "latent-coordinate smooth term disappeared during formula materialization"
                    .to_string()
            })?;
        coord.term_index = gam_problem::SmoothTermIdx::new(resolved_idx);
        if coord.manifold_auto {
            let inferred = natural_latent_manifold_for_basis(
                &spec.smooth_terms[coord.term_index.get()].basis,
                coord.feature_cols.len(),
            );
            coord.manifold = inferred.clone();
            coord.values = Arc::new(coord.values.with_manifold(inferred));
        }
    }

    let offset = resolve_offset_column(data, col_map, config.offset_column.as_deref())?;
    let latent_cloglog = if family.is_latent_cloglog() {
        let sigma = match config.frailty.clone() {
            FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Fixed { sigma },
                loading: crate::survival::lognormal_kernel::HazardLoading::Full,
            } => sigma,
            FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Fixed { .. },
                loading,
            } => {
                return Err(WorkflowError::MissingDependency {
                    reason: format!(
                        "latent-cloglog-binomial requires HazardLoading::Full, got {loading:?}"
                    ),
                }
                .into());
            }
            FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Learned { .. },
                ..
            } => {
                return Err(WorkflowError::MissingDependency {
                    reason:
                        "latent-cloglog-binomial currently requires a fixed hazard-multiplier sigma"
                            .to_string(),
                }
                .into());
            }
            FrailtySpec::GaussianShift { .. } => {
                return Err(WorkflowError::InvalidConfig {
                    reason: "latent-cloglog-binomial does not support GaussianShift frailty"
                        .to_string(),
                }
                .into());
            }
            FrailtySpec::None => {
                return Err(WorkflowError::MissingDependency {
                    reason:
                        "latent-cloglog-binomial requires config.frailty=HazardMultiplier with a fixed sigma"
                            .to_string(),
                }
                .into());
            }
        };
        Some(
            LatentCLogLogState::new(sigma)
                .map_err(|e| format!("invalid latent_cloglog state: {e}"))?,
        )
    } else {
        if config.frailty.is_active() {
            return Err(WorkflowError::InvalidConfig {
                reason: format!(
                    "config.frailty is not supported for standard family {:?}; use a frailty-aware family instead",
                    family
                ),
            }
            .into());
        }
        None
    };
    // The solver reads a mixture's components and starting ρ from `FitOptions`, not
    // from the family. The formula refuses `link(rho=...)`, so ρ starts at zero (#1598).
    let mixture_link = link_choice.as_ref().and_then(|choice| {
        choice.mixture_components.as_ref().map(|components| {
            let free = components.len().saturating_sub(1);
            MixtureLinkSpec {
                components: components.clone(),
                initial_rho: Array1::<f64>::zeros(free),
            }
        })
    });
    let optimize_mixture = mixture_link.is_some();
    // Likewise the SAS and beta-logistic shape pair. Without it and `optimize_sas`
    // the link would stay at its base link (#2094).
    let sas_link = link_choice.as_ref().and_then(|choice| {
        if choice.mixture_components.is_none()
            && matches!(choice.link, LinkFunction::Sas | LinkFunction::BetaLogistic)
        {
            Some(SasLinkSpec {
                initial_epsilon: 0.0,
                initial_log_delta: 0.0,
            })
        } else {
            None
        }
    });
    let optimize_sas = sas_link.is_some();
    let mut options = crate::fit_orchestration::canonical_standard_fit_options(
        config,
        crate::fit_orchestration::StandardFitOptionsInputs {
            latent_cloglog,
            mixture_link,
            optimize_mixture,
            sas_link,
            optimize_sas,
            firth_bias_reduction: config.firth,
            ..Default::default()
        },
    );
    options.resource_policy = policy.clone();
    // A Gaussian identity fit is exact in its coefficients, so its evidence is
    // the fit it returns.
    options.evidence_only = config.evidence_only
        && !family.is_gaussian_identity()
        && spec
            .smooth_terms
            .iter()
            .any(|term| gam_terms::smooth::adaptive_refinement_can_nest(&term.basis));
    let kappa_options = config.spatial_optimization.clone();

    let wiggle = match linkwiggle {
        Some(wiggle) if family.is_binomial() => {
            let link_kind = match link_choice.as_ref() {
                Some(c) => match StandardLink::try_from(c.link) {
                    Ok(std_link) => InverseLink::Standard(std_link),
                    // The parse gate `linkname_supports_joint_wiggle` covers only a
                    // flexible link. An explicit `linkwiggle(...)` term beside a
                    // strict sas / beta-logistic link has no joint solve, so it is
                    // refused rather than dropped from the fit.
                    Err(_) => {
                        return Err(WorkflowError::InvalidConfig {
                            reason: format!(
                                "linkwiggle(...) is not supported with link '{}'; the link \
                                 wiggle is jointly fit only on a standard link",
                                c.link.name()
                            ),
                        });
                    }
                },
                None => {
                    if let Some(state) = latent_cloglog {
                        InverseLink::LatentCLogLog(state)
                    } else {
                        InverseLink::Standard(StandardLink::Logit)
                    }
                }
            };
            Some(StandardBinomialWiggleConfig {
                link_kind,
                wiggle,
                refit_options: BlockwiseFitOptions {
                    persistent_warm_start_store: config.persistent_warm_start_store.clone(),
                    ..BlockwiseFitOptions::default()
                },
            })
        }
        _ => None,
    };
    if wiggle.is_some() {
        // The second stage refits the mean jointly with the link and reads neither.
        reject_unrealized_precision_priors(config, "link-wiggle fits", false)?;
    }
    // Keyed priors and groups address the penalty blocks of one realized design.
    if (!config.coefficient_groups.is_empty() || !config.penalty_block_gamma_priors.is_empty())
        && kappa_options.enabled
        && !drivers::spatial_length_scale_term_indices(&spec).is_empty()
    {
        inference_notes.advise(
            "coefficient_groups and precision_hyperpriors fit spatial smooths at their starting \
             length scale; it is not optimized"
                .to_string(),
        );
    }

    // Borrow the caller's projected matrix for the ordinary path. Latent
    // coordinates create an augmented matrix locally, so move that one owned
    // allocation behind a shared handle instead of cloning it into the
    // request. Either representation is clone-cheap for iterative estimators.
    let request_data = match latent_dataset {
        Some(dataset) => StandardFitData::shared(dataset.values),
        None => StandardFitData::borrowed(data.values.view()),
    };

    Ok(MaterializedModel {
        survival_time_basis: None,
        request: FitRequest::Standard(StandardFitRequest {
            data: request_data,
            y: Arc::new(y),
            weights: Arc::new(weights),
            offset: Arc::new(offset),
            spec,
            family,
            options,
            kappa_options,
            wiggle,
            coefficient_groups: config.coefficient_groups.clone(),
            penalty_block_gamma_priors: config.penalty_block_gamma_priors.clone(),
            latent_coord,
        }),
        inference_notes,
        unidentified_scalar_terms: Vec::new(),
    })
}

#[cfg(test)]
mod linkwiggle_link_tests {
    //! An explicit `linkwiggle(...)` term is fitted or refused, never dropped.
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use ndarray::Array2;

    fn binary_dataset() -> Dataset {
        let b = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let x = [-1.0, -0.7, -0.4, -0.2, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0];
        let kinds = [ColumnKindTag::Binary, ColumnKindTag::Continuous];
        Dataset {
            headers: vec!["b".to_string(), "x".to_string()],
            values: Array2::from_shape_fn((b.len(), 2), |(i, j)| [b[i], x[i]][j]),
            schema: DataSchema {
                columns: ["b", "x"]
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

    fn binomial() -> FitConfig {
        FitConfig {
            family: Some("binomial".to_string()),
            ..FitConfig::default()
        }
    }

    #[test]
    fn an_explicit_linkwiggle_beside_a_strict_sas_or_beta_logistic_link_is_refused() {
        let data = binary_dataset();
        for link in ["sas", "beta-logistic"] {
            let formula = format!("b ~ x + linkwiggle(internal_knots=4) + link(type={link})");
            let message = match materialize(&formula, &data, &binomial()) {
                Ok(_) => panic!("`{formula}` must refuse the link wiggle, not drop it"),
                Err(error) => error.to_string(),
            };
            assert!(
                message.contains("linkwiggle(...) is not supported with link"),
                "`{formula}`: unexpected refusal: {message}"
            );
        }
    }

    #[test]
    fn an_explicit_linkwiggle_on_a_standard_link_reaches_the_request() {
        let data = binary_dataset();
        let model = materialize("b ~ x + linkwiggle(internal_knots=4)", &data, &binomial())
            .expect("binomial linkwiggle materialization");
        let FitRequest::Standard(request) = model.request else {
            panic!("a binomial linkwiggle fit must be a standard request");
        };
        assert!(
            request.wiggle.is_some(),
            "the explicit linkwiggle(...) term must reach the fit"
        );
    }
}
