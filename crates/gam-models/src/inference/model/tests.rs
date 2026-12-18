use super::*;
use crate::survival::construction::SavedSurvivalTimeBasis;
use crate::survival::lognormal_kernel::FrailtySpec;
use csv::StringRecord;
use gam_data::{EncodedDataset, SchemaColumn, UnseenCategoryPolicy, encode_recordswith_schema};
use gam_problem::dispersion_cov::UnscaledPrecision;
use gam_problem::gauge::Gauge;
use gam_problem::types::{LikelihoodScaleMetadata, LogLikelihoodNormalization};
use gam_solve::constrained_posterior::{
    ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
};
use gam_solve::estimate::{FitArtifacts, FitGeometry, FittedBlock, FittedLinkState};
use gam_solve::pirls::PirlsStatus;
use gam_terms::basis::SphericalSplineBasisSpec;
use gam_terms::inference::formula_dsl::parse_formula;
use gam_terms::smooth::{
    ByVariableSpec, RandomEffectTermSpec, ShapeConstraint, SmoothBasisSpec, SmoothTermSpec,
};
use gam_terms::term_builder::build_termspec;
use ndarray::{Array1, Array2, array};

fn refusal<T, E: std::fmt::Display>(result: Result<T, E>) -> String {
    match result {
        Ok(_) => panic!("this must be refused"),
        Err(error) => error.to_string(),
    }
}

fn continuous(name: &str) -> SchemaColumn {
    SchemaColumn { name: name.to_string(), kind: ColumnKindTag::Continuous, levels: vec![] }
}

/// A categorical column with the levels a, b and c.
fn categorical(name: &str) -> SchemaColumn {
    SchemaColumn {
        name: name.to_string(),
        kind: ColumnKindTag::Categorical,
        levels: ["a", "b", "c"].map(str::to_string).to_vec(),
    }
}

/// Describes the training columns of `payload` by their kinds and ranges.
fn set_columns<const N: usize>(
    payload: &mut FittedModelPayload,
    columns: [(SchemaColumn, (f64, f64)); N],
) {
    let (columns, ranges): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
    let names = columns.iter().map(|column| column.name.clone()).collect();
    payload.set_training_feature_metadata(names, ranges);
    payload.data_schema = Some(DataSchema { columns });
}

fn empty_termspec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    }
}

fn single_smooth(basis: SmoothBasisSpec) -> TermCollectionSpec {
    TermCollectionSpec {
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "smooth".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
        }],
        ..empty_termspec()
    }
}

fn block(role: BlockRole, beta: Array1<f64>) -> FittedBlock {
    FittedBlock { beta, role, edf: 1.0, lambdas: Array1::zeros(0) }
}

fn saved_fit(blocks: Vec<FittedBlock>) -> UnifiedFitResult {
    let p: usize = blocks.iter().map(|block| block.beta.len()).sum();
    // Assembly requires the top-level λ to be the blocks' λ in block order.
    let lambdas: Array1<f64> =
        blocks.iter().flat_map(|block| block.lambdas.iter().copied()).collect();
    UnifiedFitResult::try_from_parts(gam_solve::estimate::UnifiedFitResultParts {
        blocks,
        training_sample_size: 16,
        training_response_fingerprint: None,
        log_lambdas: lambdas.mapv(f64::ln),
        lambdas,
        likelihood_family: Some(LikelihoodSpec::binomial_probit()),
        likelihood_scale: LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: 0.0,
        deviance: 0.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        outer_iterations: 0,
        outer_converged: true,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: Some(Array2::zeros((p, p))),
        covariance_corrected: Some(Array2::zeros((p, p))),
        inference: None,
        fitted_link: FittedLinkState::Standard(None),
        geometry: None,
        block_states: vec![],
        pirls_status: PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: FitArtifacts::default(),
        inner_cycles: 0,
    })
    .expect("test fixture fit must assemble")
}

/// A fit with one mean coefficient.
fn mean_fit() -> UnifiedFitResult {
    saved_fit(vec![block(BlockRole::Mean, array![0.25])])
}

/// A fit with one block of one coefficient for each role.
fn fit_with<const N: usize>(roles: [BlockRole; N]) -> UnifiedFitResult {
    saved_fit(roles.into_iter().map(|role| block(role, array![0.1])).collect())
}

fn standard_payload(
    likelihood: LikelihoodSpec,
    link: StandardLink,
    name: &str,
) -> FittedModelPayload {
    FittedModelPayload::new(
        "y ~ 1".to_string(),
        FittedFamily::Standard {
            likelihood,
            link: Some(link),
            latent_cloglog_state: None,
            mixture_state: None,
            beta_logistic_state: None,
        },
        name.to_string(),
    )
}

fn standard_gaussian_payload() -> FittedModelPayload {
    standard_payload(LikelihoodSpec::gaussian_identity(), StandardLink::Identity, "gaussian")
}

fn standard_binomial_payload() -> FittedModelPayload {
    standard_payload(LikelihoodSpec::binomial_probit(), StandardLink::Probit, "binomial")
}

fn standard_binomial_model(fit: UnifiedFitResult) -> FittedModel {
    FittedModel::from_payload(FittedModelPayload {
        fit_result: Some(fit),
        ..standard_binomial_payload()
    })
}

/// Fills in what both marginal-slope families save about their score `z` and slope.
fn with_score(mut payload: FittedModelPayload, fit: UnifiedFitResult) -> FittedModelPayload {
    payload.fit_result = Some(fit);
    set_columns(&mut payload, [(continuous("z"), (0.0, 0.0))]);
    payload.resolved_termspec = Some(empty_termspec());
    payload.resolved_slopespecs = vec![empty_termspec()];
    payload.slope_formula = Some("1".to_string());
    payload.z_columns = vec!["z".to_string()];
    payload.latent_z_normalization = Some(SavedLatentZNormalization { mean: 0.0, sd: 1.0 });
    payload.latent_measure = Some(LatentMeasureKind::StandardNormal);
    payload.baseline_slope = Some(0.0);
    payload.link = Some(InverseLink::Standard(StandardLink::Probit));
    payload
}

fn marginal_slope_payload(fit: UnifiedFitResult) -> FittedModelPayload {
    let family = FittedFamily::MarginalSlope {
        likelihood: LikelihoodSpec::binomial_probit(),
        base_link: InverseLink::Standard(StandardLink::Probit),
        frailty: FrailtySpec::None,
    };
    let payload = FittedModelPayload::new(
        "y ~ 1".to_string(),
        family,
        "bernoulli-marginal-slope".to_string(),
    );
    FittedModelPayload { marginal_baseline: Some(0.0), ..with_score(payload, fit) }
}

fn survival_payload(likelihood: &str, fit: UnifiedFitResult) -> FittedModelPayload {
    let family = FittedFamily::Survival {
        likelihood: LikelihoodSpec::royston_parmar(),
        survival_likelihood: Some(likelihood.to_string()),
        survival_distribution: Some(ResidualDistribution::Gaussian),
        frailty: FrailtySpec::None,
    };
    let payload = FittedModelPayload::new(
        "Surv(entry, exit, event) ~ 1".to_string(),
        family,
        "survival".to_string(),
    );
    FittedModelPayload {
        survival_marginal_slope_score_covariance: Some(vec![vec![1.0]]),
        ..with_score(payload, fit)
    }
}

#[test]
fn gaussian_response_scale_is_required_and_positive() {
    let mut payload = FittedModelPayload::new(
        "y ~ 1".to_string(),
        FittedFamily::LocationScale {
            likelihood: LikelihoodSpec::gaussian_identity(),
            base_link: None,
        },
        "gaussian-location-scale".to_string(),
    );
    payload.gaussian_response_scale = None;
    assert!(matches!(
        gaussian_location_scale_saved_response_scale(&payload),
        Err(FittedModelError::MissingField { .. })
    ));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        payload.gaussian_response_scale = Some(bad);
        assert!(matches!(
            gaussian_location_scale_saved_response_scale(&payload),
            Err(FittedModelError::SchemaMismatch { .. })
        ));
    }
    payload.gaussian_response_scale = Some(2.0);
    assert_eq!(gaussian_location_scale_saved_response_scale(&payload).unwrap(), 2.0);
}

#[test]
fn a_transformation_chart_round_trips_and_is_required() {
    let mut payload = FittedModelPayload::new(
        "y ~ s(x)".to_string(),
        FittedFamily::TransformationNormal { likelihood: LikelihoodSpec::gaussian_identity() },
        "transformation-normal".to_string(),
    );
    payload.fit_result = Some(saved_fit(vec![block(BlockRole::Mean, array![0.1, 0.2, -0.3])]));
    payload.data_schema = Some(DataSchema { columns: vec![continuous("y"), continuous("x")] });
    payload.set_training_feature_metadata(vec!["x".to_string()], vec![(0.0, 1.0)]);
    payload.resolved_termspec = Some(empty_termspec());
    let knots = array![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
    payload.transformation_chart =
        Some(CtnResponseChart::new(knots, 2, 0.5).expect("response chart"));

    let bytes = FittedModel::from_payload(payload.clone()).to_saved_bytes().expect("save");
    let restored = FittedModel::from_saved_bytes(&bytes).expect("load");
    assert_eq!(
        restored.transformation_chart, payload.transformation_chart,
        "the chart changed on the way through the file"
    );

    payload.transformation_chart = None;
    let error = refusal(FittedModel::from_payload(payload).validate_for_persistence());
    assert!(error.contains("transformation_chart"), "{error}");

    // A chart read from a file has not been through its constructor.
    let text = String::from_utf8(bytes).expect("UTF-8");
    assert_eq!(text.matches("\"median\":0.5").count(), 1);
    let text = text.replace("\"median\":0.5", "\"median\":null");
    let error = refusal(FittedModel::from_saved_bytes(text.as_bytes()));
    assert!(error.contains("null"), "{error}");
}

/// #2627: a scalar term materialization removed as unidentified is published on
/// the saved model with its formula, name and deciding residual.
#[test]
fn unidentified_scalar_terms_persist_on_the_saved_payload_2627() {
    let mut payload = standard_gaussian_payload();
    payload.unidentified_scalar_terms = vec![crate::fit_orchestration::UnidentifiedScalarTerm {
        formula: "bernoulli marginal-slope marginal formula".to_string(),
        term: "constant_spline_col".to_string(),
        residual_norm: 1.5e-16,
        tolerance: 4.2e-15,
    }];
    let encoded = serde_json::to_value(&payload).expect("serialize payload");
    let decoded: FittedModelPayload = serde_json::from_value(encoded).expect("reload payload");
    assert_eq!(decoded.unidentified_scalar_terms, payload.unidentified_scalar_terms);
}

/// #2601: a NaN is refused by its path in the document before anything is written, in a
/// coefficient and in an optional scalar, which the JSON round trip would reload as `None`.
#[test]
fn a_nan_never_reaches_the_disk_2601() {
    // A directory that does not exist: without the guard the save fails for another reason.
    let save = |model: FittedModel| {
        refusal(model.save_to_path(Path::new("/nonexistent-2601-finiteness-guard/model.json")))
    };
    let mut fit = mean_fit();
    fit.blocks[0].beta[0] = f64::NAN;
    let error = save(standard_binomial_model(fit));
    assert!(error.contains("non-finite float") && error.contains("beta"), "{error}");

    let with_baseline = |value| {
        FittedModel::from_payload(FittedModelPayload {
            marginal_baseline: Some(value),
            fit_result: Some(mean_fit()),
            ..standard_binomial_payload()
        })
    };
    assert!(gam_problem::ensure_serialized_floats_are_finite(&with_baseline(0.5)).is_ok());
    let error = save(with_baseline(f64::NAN));
    assert!(error.contains("marginal_baseline") && error.contains("must be finite"), "{error}");
}

/// A curved-link fit is saved only with a covariance, or with a precision whose gauge lifts it to
/// the saved coefficients.
#[test]
fn a_curved_link_model_is_saved_with_what_its_posterior_mean_needs() {
    let without_covariance = |gauge: Option<Gauge>| {
        let mut fit = mean_fit();
        fit.covariance_conditional = None;
        fit.geometry = gauge.map(|coefficient_gauge| FitGeometry {
            coefficient_gauge,
            penalized_hessian: UnscaledPrecision::wrap(array![[2.0]]),
            constrained_posterior: None,
            working: None,
        });
        standard_binomial_model(fit).validate_required_posterior_mean_state()
    };
    let error = refusal(without_covariance(None));
    assert!(error.contains("posterior mean"), "{error}");
    assert!(error.contains("covariance or penalized precision"), "{error}");
    without_covariance(Some(Gauge::identity(&[1]))).expect("a precision in the saved frame");
    without_covariance(Some(Gauge::from_block_transforms(&[array![[2.0]]])))
        .expect("prediction lifts the inverse of an active-coordinate precision");
    let other = Gauge::from_block_transforms(&[array![[2.0], [1.0]]]);
    let error = refusal(without_covariance(Some(other)));
    assert!(error.contains("lifts to 2 coefficients instead of 1"), "{error}");

    let model = standard_binomial_model(mean_fit());
    model.validate_required_posterior_mean_state().expect("a covariance completes the fit");
    let json = serde_json::to_string(&model).expect("serialize fitted model");
    let restored: FittedModel = serde_json::from_str(&json).expect("restore fitted model");
    restored.validate_required_posterior_mean_state().expect("the state survives the file");
    let covariance = |model: &FittedModel| {
        model.payload().fit_result.as_ref().and_then(UnifiedFitResult::beta_covariance).cloned()
    };
    assert_eq!(covariance(&restored), covariance(&model));
}

/// gam#3008: a curved-link fit that converged on a constraint boundary and
/// declined its posterior moments (indefinite precision) persists as its
/// mode under the typed decline. Save/load validation accepts it, and the
/// posterior-mean refusal is the decline's own reason, never a strict
/// Cholesky of the declined precision reported as a corrupt payload.
#[test]
fn curved_link_persistence_keeps_a_declined_boundary_mode_3008() {
    let mut fit = saved_fit(vec![block(BlockRole::Mean, array![0.0, 0.5])]);
    fit.covariance_conditional = None;
    fit.covariance_corrected = None;
    fit.geometry = Some(FitGeometry {
        coefficient_gauge: Gauge::identity(&[2]),
        penalized_hessian: array![[1.0, 0.0], [0.0, -2.0]].into(),
        constrained_posterior: Some(ConstrainedPosteriorGeometry::with_decline(
            gam_problem::LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
                .expect("a 1x2 inequality system with a matching bound is well formed"),
            array![0.0, 0.5],
            ConePosteriorMomentDecline {
                ambient_precision_failure: "fixture: the ambient precision is indefinite"
                    .to_string(),
                properness: ConePropernessEvidence::CertificationFailed {
                    reason: "fixture: the cone-truncated posterior is improper".to_string(),
                },
                active_rows: vec![0],
            },
        )),
        working: None,
    });
    let model = standard_binomial_model(fit);
    model
        .validate_required_posterior_mean_state()
        .expect("a declined boundary mode is a persistable converged fit");
    let fit = model.payload().fit_result.as_ref().expect("the model carries its fit");
    let error = refusal(fit.require_posterior_mean("posterior-mean prediction"));
    assert!(error.contains("the ambient precision is indefinite"), "{error}");
    assert!(!error.contains("Cholesky"), "{error}");
}

/// #1064: a dispersion location-scale (#913) model of each of the four mean families is
/// classified as `DispersionLocationScale`, never as the binomial threshold-scale class.
#[test]
fn dispersion_location_scale_payload_is_not_classified_binomial() {
    let log = InverseLink::Standard(StandardLink::Log);
    for likelihood in [
        LikelihoodSpec::gamma_log(),
        LikelihoodSpec::new(
            ResponseFamily::NegativeBinomial { theta: 1.0, theta_fixed: false },
            log.clone(),
        ),
        LikelihoodSpec::new(
            ResponseFamily::Beta { phi: 1.0 },
            InverseLink::Standard(StandardLink::Logit),
        ),
        LikelihoodSpec::new(ResponseFamily::Tweedie { p: 1.5 }, log.clone()),
    ] {
        let response = likelihood.response.clone();
        let mut payload = FittedModelPayload::new(
            "y ~ x".to_string(),
            FittedFamily::LocationScale { base_link: Some(likelihood.link.clone()), likelihood },
            "dispersion-location-scale".to_string(),
        );
        payload.data_schema = Some(DataSchema { columns: vec![continuous("y"), continuous("x")] });
        payload.set_training_feature_metadata(vec!["x".to_string()], vec![(-1.0, 1.0)]);
        payload.resolved_termspec = Some(empty_termspec());
        payload.resolved_termspec_noise = Some(empty_termspec());
        payload.formula_noise = Some("x".to_string());
        payload.link = Some(log.clone());
        assert_eq!(
            FittedModel::from_payload(payload).predict_model_class(),
            PredictModelClass::DispersionLocationScale,
            "{response:?}"
        );
    }
}

#[test]
fn axis_clip_leaves_numeric_random_effect_group_axis_unclipped() {
    let data = array![[100.0], [-100.0]];
    let col_map = HashMap::from([("g".to_string(), 0usize)]);
    let mut payload = standard_gaussian_payload();
    set_columns(&mut payload, [(continuous("g"), (0.0, 7.0))]);
    payload.resolved_termspec = Some(empty_termspec());
    let clipped = FittedModel::from_payload(payload.clone())
        .axis_clip_to_training_ranges(data.view(), &col_map)
        .expect("ordinary continuous axis should clip outside the training range");
    assert_eq!(clipped.column(0).to_vec(), vec![7.0, 0.0]);

    payload.resolved_termspec = Some(TermCollectionSpec {
        random_effect_terms: vec![
            RandomEffectTermSpec::of_factor("g", 0, true).with_levels(&[0.0, 7.0]),
        ],
        ..empty_termspec()
    });
    let grouped = FittedModel::from_payload(payload);
    assert_eq!(grouped.random_effect_group_columns(), HashSet::from(["g".to_string()]));
    assert_eq!(
        grouped.axis_clip_to_training_ranges(data.view(), &col_map),
        None,
        "numeric group labels must reach RandomEffectOperator as unseen levels, not be clipped to boundary seen levels"
    );
}

/// A `sphere(lat, lon)` smooth must get the same predict-time axis
/// treatment wherever it sits: on the mean surface, on the noise/scale
/// surface, or wrapped in a numeric `by=`. Longitude is periodic and is
/// never clipped; latitude is clipped to the manifold bounds `[-90, 90]`,
/// not to the sampled latitude range.
#[test]
fn axis_clip_treats_noise_and_by_wrapped_sphere_like_a_mean_sphere() {
    let sphere = SmoothBasisSpec::Sphere {
        feature_cols: vec![0, 1],
        spec: SphericalSplineBasisSpec::default(),
    };
    let data = array![[85.0, 170.0, 0.5], [-95.0, -175.0, -0.5], [20.0, 10.0, 0.0]];
    let col_map = HashMap::from([("lat", 0), ("lon", 1), ("z", 2)].map(|(n, i)| (n.to_string(), i)));
    let mut base = standard_gaussian_payload();
    set_columns(
        &mut base,
        [
            (continuous("lat"), (-10.0, 40.0)),
            (continuous("lon"), (-20.0, 60.0)),
            (continuous("z"), (-1.0, 1.0)),
        ],
    );
    base.resolved_termspec = Some(empty_termspec());

    let mut mean_surface = base.clone();
    mean_surface.resolved_termspec = Some(single_smooth(sphere.clone()));
    let mut noise_surface = base.clone();
    noise_surface.resolved_termspec_noise = Some(single_smooth(sphere.clone()));
    let mut by_wrapped = base;
    by_wrapped.resolved_termspec = Some(single_smooth(SmoothBasisSpec::ByVariable {
        inner: Box::new(sphere),
        by_col: 2,
        by: ByVariableSpec::Numeric,
    }));
    for (label, payload) in
        [("mean", mean_surface), ("noise", noise_surface), ("by=-wrapped", by_wrapped)]
    {
        let clipped = FittedModel::from_payload(payload)
            .axis_clip_to_training_ranges(data.view(), &col_map)
            .unwrap_or_else(|| panic!("{label}: the -95 latitude must clip to the pole"));
        assert_eq!(clipped.column(0).to_vec(), vec![85.0, -90.0, 20.0], "{label}: latitude");
        assert_eq!(clipped.column(1).to_vec(), vec![170.0, -175.0, 10.0], "{label}: longitude");
    }
}

/// Encodes one new row with this level of `g` as prediction and the schema check do: only the
/// model's random-effect groups may hold a level the fit has not seen.
fn encode_level(model: &FittedModel, level: &str) -> Result<EncodedDataset, String> {
    encode_recordswith_schema(
        vec!["g".to_string()],
        vec![StringRecord::from(vec![level])],
        &DataSchema { columns: vec![categorical("g")] },
        UnseenCategoryPolicy::encode_unknown_for_columns(model.random_effect_group_columns()),
    )
}

/// #2102/#2137: a FIXED categorical factor, a bare `y ~ g` or an explicit
/// `y ~ factor(g)`, raises a schema mismatch on an unseen level; it must NOT be silently mapped
/// to the factor's centering point (the across-level average). Only a genuine
/// random effect (`group(g)`/`s(g, bs="re")`) takes a held-out group, as the population mean.
#[test]
fn bare_categorical_fixed_factor_unseen_level_rejected_by_predict_encode() {
    let level_of_row = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    let train = EncodedDataset {
        headers: vec!["y".to_string(), "g".to_string()],
        values: Array2::from_shape_fn((6, 2), |(row, _)| level_of_row[row]),
        schema: DataSchema { columns: vec![continuous("y"), categorical("g")] },
        column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Categorical],
    };
    for (formula, takes_an_unseen_level) in [
        ("y ~ g", false),
        ("y ~ factor(g)", false),
        ("y ~ group(g)", true),
        ("y ~ s(g, bs=\"re\")", true),
    ] {
        let parsed = parse_formula(formula).expect("formula parses");
        let spec = build_termspec(&parsed.terms, &train, &train.column_map(), &mut Vec::new())
            .unwrap_or_else(|err| panic!("`{formula}` must build a term spec, got: {err:?}"));
        let mut payload = standard_gaussian_payload();
        set_columns(
            &mut payload,
            [(continuous("y"), (0.0, 2.0)), (categorical("g"), (0.0, 2.0))],
        );
        payload.resolved_termspec = Some(spec);
        let model = FittedModel::from_payload(payload);
        assert_eq!(
            model.random_effect_group_columns().contains("g"),
            takes_an_unseen_level,
            "{formula}"
        );
        encode_level(&model, "a").unwrap_or_else(|err| panic!("{formula}, seen level: {err}"));
        match encode_level(&model, "TYPO") {
            Ok(_) => assert!(takes_an_unseen_level, "{formula} took an unseen level"),
            Err(err) => {
                assert!(!takes_an_unseen_level, "{formula}: {err}");
                assert!(err.contains("unseen level"), "{formula}: {err}");
            }
        }
    }
}

/// `y ~ s(x, by=g) + group(g)`: the random intercept alone would tolerate
/// an unseen `g`, but the per-level curves `f_g(x)` have no population
/// fallback. The `by=` level gate reads an out-of-vocabulary code as "no
/// level matches", so a lenient encode silently drops `f_g(x)` from the
/// prediction. Such a column must reach the strict schema encode. A
/// `group(g)` whose column carries no per-level curve stays lenient.
#[test]
fn group_column_with_per_level_curves_is_not_lenient_on_unseen_levels() {
    let model_with_curves_of = |by_col: usize| {
        let mut payload = standard_gaussian_payload();
        set_columns(
            &mut payload,
            [
                (continuous("x"), (0.0, 1.0)),
                (categorical("g"), (0.0, 2.0)),
                (categorical("h"), (0.0, 2.0)),
            ],
        );
        payload.resolved_termspec = Some(TermCollectionSpec {
            random_effect_terms: vec![RandomEffectTermSpec::of_factor("g", 1, true)],
            ..single_smooth(SmoothBasisSpec::ByVariable {
                // Only the wrapper's grouping column is read.
                inner: Box::new(SmoothBasisSpec::Sphere {
                    feature_cols: vec![0, 0],
                    spec: SphericalSplineBasisSpec::default(),
                }),
                by_col,
                by: ByVariableSpec::Level {
                    value_bits: 0.0_f64.to_bits(),
                    label: "a".to_string(),
                },
            })
        });
        FittedModel::from_payload(payload)
    };
    let by_g = model_with_curves_of(1);
    assert!(!by_g.random_effect_group_columns().contains("g"));
    let error = refusal(encode_level(&by_g, "NEW"));
    assert!(error.contains("unseen level"), "{error}");

    let by_h = model_with_curves_of(2);
    assert!(by_h.random_effect_group_columns().contains("g"));
    encode_level(&by_h, "NEW").expect("group(g) alone tolerates an unseen level");
}

#[test]
fn a_deviation_runtime_wider_than_its_block_is_refused() {
    let of_two = DeviationRuntime::from_tables(vec![-1.0, 1.0], 0.0, vec![Array2::zeros((1, 2)); 4])
        .expect("a deviation of zero");
    let mut bernoulli = marginal_slope_payload(fit_with([
        BlockRole::Mean,
        BlockRole::Scale,
        BlockRole::Mean,
    ]));
    bernoulli.score_warp_runtime = Some(of_two.clone());
    let error = refusal(FittedModel::from_payload(bernoulli).validate_for_persistence());
    assert!(error.contains("score-warp coefficient mismatch"), "{error}");

    let mut survival = survival_payload(
        "marginal-slope",
        fit_with([BlockRole::Time, BlockRole::Mean, BlockRole::Scale, BlockRole::LinkWiggle]),
    );
    survival.link_deviation_runtime = Some(of_two);
    let error = refusal(FittedModel::from_payload(survival).saved_prediction_runtime());
    assert!(error.contains("link-deviation coefficient mismatch"), "{error}");
}

/// A survival model is saved with its whole time basis. No transformation or Weibull fit has a
/// time wiggle, so nothing reads one back: a file that carries it is refused instead of predicted
/// without it.
#[test]
fn a_survival_model_is_saved_with_its_whole_time_basis() {
    let fit = || fit_with([BlockRole::Time, BlockRole::Mean, BlockRole::Scale]);
    let refused = |payload: &FittedModelPayload, named: &str| {
        let error = refusal(FittedModel::from_payload(payload.clone()).validate_for_persistence());
        assert!(error.contains(named), "{named}: {error}");
    };
    let mut payload = survival_payload("marginal-slope", fit());
    refused(&payload, "missing survival_time_basis");
    payload.survival_time_basis = Some("ispline".to_string());
    refused(&payload, "missing survival_time_anchor");

    let mut payload = survival_payload("transformation", fit());
    payload.survival_time_basis = Some("ispline".to_string());
    payload.survival_time_anchor = Some(0.25);
    payload.baseline_timewiggle_knots = Some(vec![0.0, 0.0, 1.0, 1.0]);
    payload.baseline_timewiggle_degree = Some(3);
    payload.baseline_timewiggle_penalty_orders = Some(vec![2]);
    payload.baseline_timewiggle_double_penalty = Some(false);
    payload.beta_baseline_timewiggle = Some(vec![0.1]);
    refused(&payload, "carries a timewiggle(...)");

    payload.apply_survival_time_basis(&SavedSurvivalTimeBasis {
        basisname: "royston-parmar".to_string(),
        degree: Some(3),
        knots: Some(vec![0.0, 1.0, 2.0]),
        keep_cols: Some(vec![0, 2]),
        anchor: 0.5,
    });
    assert_eq!(payload.survival_time_basis.as_deref(), Some("royston-parmar"));
    assert_eq!(payload.survival_time_degree, Some(3));
    assert_eq!(payload.survival_time_knots, Some(vec![0.0, 1.0, 2.0]));
    assert_eq!(payload.survival_time_keep_cols, Some(vec![0, 2]));
    assert_eq!(payload.survival_time_anchor, Some(0.5));
}

/// #3350: a saved GAM file is the `gam` envelope at exactly
/// `MODEL_PAYLOAD_VERSION`. A document of another version, of another kind,
/// or from before the envelope is refused by name before its model is read,
/// with the remedy (refit), and a document whose model does not parse is
/// corrupt rather than stale.
#[test]
fn a_saved_model_of_another_version_or_kind_is_refused_by_name_3350() {
    let payload = serde_json::to_value(standard_gaussian_payload()).expect("serialize payload");
    let refused = |document: &str| -> FittedModelError {
        match FittedModel::from_saved_bytes(document.as_bytes()) {
            Ok(_) => panic!("refused document loaded: {document}"),
            Err(error) => error,
        }
    };
    // The reader streams the header, so each document is written header first as
    // a saved one is: `serde_json::json!` sorts its keys and would put `model`
    // before `version`, and every document would then be refused for a missing
    // version rather than for the one it names.
    let document = |kind: &str, version: u32, model: &serde_json::Value| {
        format!("{{\"kind\":\"{kind}\",\"version\":{version},\"model\":{model}}}")
    };
    // Every version but this binary's own, not just its immediate neighbours (#3001).
    let mut documents: Vec<(String, String)> = (0..MODEL_PAYLOAD_VERSION)
        .chain([MODEL_PAYLOAD_VERSION + 1])
        .map(|version| (document("gam", version, &payload), format!("has version {version};")))
        .collect();
    documents.push((
        document("joint", MODEL_PAYLOAD_VERSION, &payload),
        "is of kind \"joint\"".to_string(),
    ));
    documents.push((
        serde_json::json!({"model_type": "standard", "payload": payload}).to_string(),
        "names no kind".to_string(),
    ));
    for (document, named) in documents {
        let error = refused(&document);
        assert!(matches!(error, FittedModelError::SchemaMismatch { .. }), "{named}: {error}");
        let error = error.to_string();
        assert!(error.contains("refit") && error.contains(&named), "{named}: {error}");
    }
    let sas = serde_json::json!({"link": {"Sas": {"epsilon": 0.1, "log_delta": 0.0, "delta": 1.0}}});
    let error = refused(&document("gam", 56, &sas)).to_string();
    assert!(error.starts_with("unknown link `sas`; use `beta-logistic`"), "{error}");
    assert!(error.contains("refit"), "{error}");
    let error = refused(&document("gam", MODEL_PAYLOAD_VERSION, &serde_json::json!({"formula": 42})));
    assert!(matches!(error, FittedModelError::PayloadCorrupt { .. }), "{error}");
}

/// #3350: inside its envelope the model stands once: no `version` or `model_type` of its own and no
/// second copy of the fit.
#[test]
fn a_saved_model_is_one_envelope_holding_the_fit_once_3350() {
    let model = FittedModel::from_payload(FittedModelPayload {
        fit_result: Some(mean_fit()),
        ..standard_gaussian_payload()
    });
    let text = serde_json::to_string(&model).expect("serialize model");
    let document: serde_json::Value = serde_json::from_str(&text).expect("parse document");
    let saved = document.as_object().expect("model object");
    assert!(saved.contains_key("fit_result"));
    for absent in ["unified", "version", "model_type"] {
        assert!(!saved.contains_key(absent), "{absent}");
    }
    let restored: FittedModel = serde_json::from_str(&text).expect("restore model");
    assert_eq!(restored.predict_model_class(), model.predict_model_class());
    assert_eq!(
        serde_json::to_string(&restored).expect("reserialize"),
        text,
        "the payload round-trips byte for byte"
    );
}

/// #2902 row 34: a binomial beta-logistic model round-trips through the
/// saved-model wire format with its link state and coefficients bit for bit,
/// so a restored model predicts through the standardized link it was fitted with.
#[test]
fn a_beta_logistic_model_round_trips_its_standardized_link_2902() {
    let state = BetaLogisticState { epsilon: 0.1, log_delta: -0.2 };
    let mut payload = standard_binomial_payload();
    payload.family_state = FittedFamily::Standard {
        likelihood: LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::BetaLogistic(state),
        ),
        link: None,
        latent_cloglog_state: None,
        mixture_state: None,
        beta_logistic_state: Some(state),
    };
    payload.fit_result = Some(mean_fit());
    let model = FittedModel::from_payload(payload);
    let json = serde_json::to_string(&model).expect("serialize fitted model");
    let restored: FittedModel = serde_json::from_str(&json).expect("restore fitted model");
    let saved = restored
        .saved_beta_logistic_state()
        .expect("restored link state")
        .expect("the restored model carries a beta-logistic state");
    let bits = |state: BetaLogisticState| [state.epsilon, state.log_delta].map(f64::to_bits);
    assert_eq!(bits(saved), bits(state));
    let coefficients = |model: &FittedModel| {
        model.payload().fit_result.as_ref().expect("saved fit").beta.mapv(f64::to_bits)
    };
    assert_eq!(coefficients(&restored), coefficients(&model));
}

/// A location-scale fit's resolved spec is the location predictor's, so the
/// rebuilt layout is checked against the Location block's λ alone; the
/// trailing Scale block's λ belong to the noise predictor. Counting both
/// refused every Gaussian location-scale summary table as a stale layout.
#[test]
fn a_location_scale_fit_checks_the_location_block_lambdas() {
    let location = || FittedBlock {
        lambdas: Array1::ones(4),
        ..block(BlockRole::Location, Array1::zeros(3))
    };
    let scale = || FittedBlock {
        lambdas: Array1::ones(2),
        ..block(BlockRole::Scale, Array1::zeros(2))
    };
    let fit = saved_fit(vec![location(), scale()]);
    assert!(saved_lambdas_index_rebuilt_layout(4, &fit, "replay").is_ok());
    let stale = refusal(saved_lambdas_index_rebuilt_layout(6, &fit, "replay"));
    assert!(stale.contains("4 smoothing parameters"), "{stale}");

    let scale_first = saved_fit(vec![scale(), location()]);
    let shifted = refusal(saved_lambdas_index_rebuilt_layout(4, &scale_first, "replay"));
    assert!(shifted.contains("not the fit's leading block"), "{shifted}");
}

/// gam#4471: a summary refusal keeps the category of the step that refused. A saved model without
/// its fit result is a data refusal the caller fixes by refitting, and reaches every front end as
/// that.
#[test]
fn a_summary_refusal_keeps_its_engine_category_4471() {
    let model = FittedModel::from_payload(standard_binomial_payload());
    let err = match crate::inference::saved_summary::saved_model_summary(&model) {
        Ok(_) => panic!("a model without its fit result has no summary"),
        Err(err) => err,
    };
    assert_eq!(err.error_category(), gam_problem::ErrorCategory::Data, "{err}");
    assert!(
        matches!(err, gam_solve::model_types::EstimationError::InvalidInput(ref reason)
            if reason.contains("fit_result")),
        "the refusal must name the missing payload field: {err:?}"
    );
}
