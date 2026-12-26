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

    // A row's weight counts that many observations only where the family reads
    // weights as frequencies; otherwise each positive-weight row counts once.
    let observations = if family.prior_weights_are_frequencies() {
        weights.clone()
    } else {
        weights.mapv(|w| if w > 0.0 { 1.0 } else { 0.0 })
    };
    let mut spec = build_termspec_with_geometry_and_overrides(
        &parsed.terms,
        data,
        col_map,
        &mut inference_notes,
        &config.smooths,
        config
            .adaptive_resolution
            .as_deref()
            .map(|resolutions| AdaptivePlan {
                resolutions,
                observations: observations.view(),
                lengths: &config.start_lengths,
            }),
    )?;
    center_on_observations(&mut spec, observations.view());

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
    // Likewise the beta-logistic shape pair. Without it and `optimize_beta_logistic` the link
    // would stay the logit (#2094).
    let beta_logistic = link_choice
        .as_ref()
        .filter(|choice| {
            choice.mixture_components.is_none() && choice.link == LinkFunction::BetaLogistic
        })
        .map(|_| BetaLogisticState::default());
    // The one place that sets them, so that every front end fits a model the same way (#1196).
    let options = FitOptions {
        latent_cloglog,
        optimize_mixture: mixture_link.is_some(),
        mixture_link,
        optimize_beta_logistic: beta_logistic.is_some(),
        beta_logistic,
        // `predict --uncertainty` needs the posterior covariance of every family.
        compute_inference: true,
        // For the loops that still take a count: the negative-binomial alternation, the LAWS
        // iterations of an expectile and the search of a bounded effect. Each refuses with a typed
        // error when it runs out without its certificate. The REML search takes none (#2817).
        max_iter: 200,
        // Resolves the strengths to the optimizer's precision (a projected gradient of about 1e-7),
        // so that a weight of `c` selects what `c` copies of the row select (#893).
        tol: 1e-10,
        firth_bias_reduction: config.firth,
        // A Gaussian identity fit is exact in its coefficients, so its evidence is
        // the fit it returns. Under constraints it is not: the moments of the
        // truncated posterior can cost more than the search. A learned link's joint
        // fit always ends with its posterior, so it too is the fit it returns.
        evidence_only: config.evidence_only
            && linkwiggle.is_none()
            && (!family.is_gaussian_identity() || spec.has_constrained_terms())
            && spec.smooth_terms.iter().any(|term| {
                gam_terms::smooth::grows_with_the_rows(&term.basis)
                    && gam_terms::smooth::adaptive_refinement_can_nest(&term.basis)
            }),
        start_log_strengths: config.start_log_strengths.clone(),
        start_likelihood: config.start_likelihood.clone(),
        ..FitOptions::default()
    };
    let kappa_options = config.spatial_optimization.clone();

    let wiggle = match linkwiggle {
        Some(wiggle) if family.is_binomial() => {
            let link_kind = match link_choice.as_ref() {
                Some(c) => match StandardLink::try_from(c.link) {
                    Ok(std_link) => InverseLink::Standard(std_link),
                    // The parser refuses `flexible(beta-logistic)`. A `linkwiggle(...)` beside
                    // that link has no joint solve either, and is refused and not dropped.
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
                refit_options: BlockwiseFitOptions::default(),
            })
        }
        _ => None,
    };
    if wiggle.is_some() {
        // The second stage refits the mean jointly with the link and does not read them.
        reject_unrealized_precision_priors(config, "a flexible link")?;
    }

    Ok(MaterializedModel {
        survival_time_basis: None,
        request: FitRequest::Standard(StandardFitRequest {
            data: data.values.view(),
            y: Arc::new(y),
            weights: Arc::new(weights),
            offset: Arc::new(offset),
            spec,
            family,
            options,
            kappa_options,
            wiggle,
            penalty_block_gamma_priors: config.penalty_block_gamma_priors.clone(),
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
    fn an_explicit_linkwiggle_beside_a_strict_beta_logistic_link_is_refused() {
        let formula = "b ~ x + linkwiggle(internal_knots=4) + link(type=beta-logistic)";
        let message = match materialize(formula, &binary_dataset(), &binomial()) {
            Ok(_) => panic!("the link wiggle must be refused, not dropped"),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("linkwiggle(...) is not supported with link"), "{message}");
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

    /// A fit that stops at its evidence is run once more in full at the size it chose. A learned
    /// link's fit is already complete there.
    #[test]
    fn a_learned_link_is_not_fitted_twice_at_the_size_it_chose() {
        let data = binary_dataset();
        let sizing = FitConfig { evidence_only: true, ..binomial() };
        for (formula, stops_early) in [
            ("b ~ s(x)", true),
            // Its size is known, and its knots seldom move.
            ("b ~ s(x, k=5)", false),
            ("b ~ s(x) + link(type=flexible(probit))", false),
        ] {
            let model = materialize(formula, &data, &sizing).expect(formula);
            let FitRequest::Standard(request) = model.request else {
                panic!("`{formula}` must be a standard request");
            };
            assert_eq!(request.wiggle.is_some(), formula.contains("link("), "`{formula}`");
            assert_eq!(request.options.evidence_only, stops_early, "`{formula}`");
        }
    }
}
