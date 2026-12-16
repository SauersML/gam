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
    let y_col = resolve_role_col(col_map, &parsed.response, "response")?;
    let mut y = resolve_continuous_column(data, col_map, &parsed.response, "response")?;
    let y_kind = response_column_kind(data, y_col);
    let mut inference_notes = FitNotes::default();
    let weights = resolve_fit_weight_column(data, col_map, config.weight_column.as_deref())?;
    reject_too_few_rows_for_formula(parsed, weights.view())?;

    let link_choice = effective_link_choice_for_materialize(parsed, config)?;
    let family = resolve_family(
        config.family.as_deref(),
        config.negative_binomial_theta,
        link_choice.as_ref(),
        y.view(),
        y_kind.clone(),
        &parsed.response,
    )?;
    code_two_level_label_response(
        &family,
        &y_kind,
        &mut y,
        &parsed.response,
        &mut inference_notes,
    );

    // Per-family response-support validation (#335 Gamma requires y > 0;
    // #337 NegativeBinomial requires non-negative integer counts; #4572 Poisson
    // takes any finite non-negative response;
    // mirrors the Beta (0,1)-support check in the external-design GLM path).
    // The family itself owns the check — see
    // `ResponseFamily::validate_response_support` — so adding a new family
    // that constrains its support is a single edit on the type, not a
    // coordinated update across every materializer. Only positive-weight rows
    // are judged: a zero weight excludes its row from the likelihood.
    validate_response_against_family(&family, y.view(), weights.view(), &parsed.response)?;

    // An explicit `linkwiggle(...)` term is only wired into the fit below for a
    // binomial family; reject it for a non-binomial response rather than drop
    // it silently (#371).
    reject_explicit_linkwiggle_for_nonbinomial(parsed, &family)?;
    reject_flexible_link_for_nonbinomial(link_choice.as_ref(), &family)?;

    let effective_linkwiggle =
        effectivelinkwiggle_formulaspec(parsed.linkwiggle.as_ref(), link_choice.as_ref());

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
        refuse_periodic_duchon_of_latent(&spec.smooth_terms[resolved_idx].basis)?;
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
    // Standard-fit `FitOptions` are built through the single shared policy
    // source (#1196) so the formula/Python path and the `gam` CLI cannot
    // resolve a different outer-REML optimization policy for the same model.
    // The SAS link state is folded into the `family`/`link` by `resolve_family`
    // and rebuilt from `FitOptions.sas_link` by the standard path, so the
    // formula path leaves `sas_link` empty.
    //
    // The blended/mixture link, however, is NOT self-sufficient on the family
    // alone: the binomial-mixture solver guard (`fit_gamwith_penalty_specs...`
    // in gam-solve) requires `FitOptions.mixture_link` to be `Some` for any
    // `is_binomial_mixture()` family, and the joint mixing-weight solve reads
    // its component set + initial ρ from that field. The `gam` CLI populates it
    // (run_fit.rs `mixture_linkspec`); the formula/Python path used to leave it
    // `None`, so a `link(type=blended(...))` formula fit aborted immediately
    // with `BinomialMixture requires mixture_link specification` before reaching
    // the solver (#1598, the Python-side analogue of #1128/#1160). Thread the
    // parsed `blended(...)`/`mixture(...)` component spec into `mixture_link`
    // here so the formula/Python path reaches the same solver the CLI does.
    //
    // The formula path rejects `link(rho=...)`
    // (`effective_link_choice_for_materialize`), so the initial ρ is always the
    // canonical zero seed of length `n_components - 1`, exactly mirroring what
    // `resolve_family` embeds into the mixture link state.
    let mixture_link = link_choice.as_ref().and_then(|choice| {
        choice.mixture_components.as_ref().map(|components| {
            let free = components.len().saturating_sub(1);
            MixtureLinkSpec {
                components: components.clone(),
                initial_rho: Array1::<f64>::zeros(free),
            }
        })
    });
    // A blended/mixture link is only an actual mixture when its mixing weights
    // are jointly optimized; with `optimize_mixture=false` the solver freezes ρ
    // at the zero seed and the fit collapses to the first component's pure link.
    // The CLI sets `optimize_mixture: true` whenever it builds a mixture spec
    // (run_fit.rs); mirror that so the formula/Python path actually fits the
    // mixture rather than silently degrading to plain logit (#1598).
    let optimize_mixture = mixture_link.is_some();
    // The learnable `sas` (sinh-arcsinh) and `beta-logistic` links carry a
    // shape pair `(epsilon, log_delta)` that is only fit when `optimize_sas` is
    // set: that flag tells the outer optimizer to append the SAS coords. With
    // `optimize_sas=false` the solver sets `sas_dim=0` and freezes the shape at
    // its init, where `sas` == probit and `beta-logistic` == logit, so the
    // learnable link silently degrades to its plain base link. `resolve_family`
    // embeds only the canonical zero-seed placeholder into the family; the
    // effective link is rebuilt from `FitOptions.sas_link`, so the
    // formula/Python path MUST populate that field and enable optimization,
    // exactly as the `gam` CLI does (run_fit.rs `sas_linkspec` / `optimize_sas`).
    // Leaving them at their defaults made the fit a no-op (#2094, the SAS
    // analogue of the mixture-link freeze fixed in #1598).
    let sas_link = link_choice.as_ref().and_then(|choice| {
        if choice.mixture_components.is_none()
            && matches!(choice.link, LinkFunction::Sas | LinkFunction::BetaLogistic)
        {
            // The formula DSL carries no `sas_init`/`beta_logistic_init`
            // override, so the canonical zero seed is used — identical to what
            // `resolve_family` embeds and to the CLI's default when no explicit
            // init is supplied.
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
    let kappa_options = config.spatial_optimization.clone();

    let wiggle = match effective_linkwiggle.as_ref() {
        Some(cfg) if family.is_binomial() => {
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
                wiggle: LinkWiggleConfig {
                    degree: cfg.degree,
                    num_internal_knots: cfg.num_internal_knots,
                    penalty_orders: cfg.penalty_orders.clone(),
                    double_penalty: cfg.double_penalty,
                },
                // The second-stage refit options live inside the wiggle config so
                // the pilot can't be configured without them (see
                // `StandardBinomialWiggleConfig` doc + #320). Magic-by-default:
                // no caller-supplied options are required for the Python /
                // formula-DSL path.
                refit_options: BlockwiseFitOptions {
                    // The link-wiggle refit is a custom-family solve, and
                    // `BlockwiseFitOptions::default()` leaves `compute_covariance`
                    // OFF -- which makes `compute_joint_covariance_required` return
                    // `Ok(None)` and strands the saved model with no joint
                    // covariance at all. Every other custom-family consumer whose
                    // saved model has to serve inference (marginal-slope,
                    // multinomial, location-scale) turns it on explicitly. A fitted
                    // link-wiggle model owes external callers its
                    // `[Mean, LinkWiggle]` variance and mean--wiggle cross terms, so
                    // it must too (#2299). The posterior mean is the default
                    // estimand for this curved link, so covariance factorization is
                    // part of fit assembly: an improper or unfactorizable posterior
                    // refuses the fit instead of minting a mode-only artifact.
                    compute_covariance: true,
                    persistent_warm_start_store: config.persistent_warm_start_store.clone(),
                    ..BlockwiseFitOptions::default()
                },
            })
        }
        _ => None,
    };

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
