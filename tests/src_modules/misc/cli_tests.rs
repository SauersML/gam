use super::{
    CliError, IdColumn, SavedModel, load_datasetwith_model_schema_extra, write_prediction_csv,
};
use super::{
    Cli, Command, InferenceCovarianceMode, run_fit, run_generate, run_partial_effect, run_predict,
};
use crate::config_resolve::{
    SurvivalInverseLinkInput, parse_survival_inverse_link as parse_config_survival_inverse_link,
};
use clap::Parser;
use gam::inference::formula_dsl::parse_matching_auxiliary_formula;
use gam::smooth::collect_smooth_structure_warnings;
use gam_data::DataSchema;

use csv::StringRecord;
use gam::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
    BasisOptions, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    MaternBasisSpec, MaternNu, OneDimensionalBoundary, SpatialIdentifiability,
};
use gam::estimate::{
    BlockRole, FitGeometry, FittedBlock, FittedLinkState, UnifiedFitResultParts,
};
use gam::families::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalTimeBasisConfig,
    build_survival_time_basis, evaluate_survival_baseline,
};
use gam::families::survival::location_scale::SurvivalLocationScaleTimeParameterization;
use gam::families::survival::lognormal_kernel::FrailtyScale;
use gam::families::wiggle::monotone_wiggle_basis_with_derivative_order;
use gam::generative::sampleobservation_seeded_replicates;
use gam::inference::data::{
    EncodedDataset as Dataset, UnseenCategoryPolicy, encode_recordswith_schema,
    load_dataset_projected,
};
use gam::inference::model::{ColumnKindTag, FittedFamily, FittedModelPayload, SchemaColumn};
use gam::probability::normal_cdf;
use gam::smooth::{
    LinearCoefficientGeometry, LinearTermSpec, SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec,
};
use gam::solver::gauge::Gauge;
use gam::types::{
    InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, LogLikelihoodNormalization,
    ResponseFamily, StandardLink,
};
use gam_predict::{PredictOptions, generative_spec_for_saved_model, predict_table};
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::tempdir;

/// Saved-fit fixtures: rebuild a `UnifiedFitResult` from saved summary parts, the
/// way a saved model's `fit_result` is laid out. Only tests build fits this way now
/// that every fit route saves through the library's payload service.
mod saved_fit_fixtures {
use crate::*;
use gam::estimate::{FittedLinkState, UnifiedFitResult};
use gam::types::{LikelihoodScaleMetadata, LikelihoodSpec, LogLikelihoodNormalization};
use ndarray::s;

pub(crate) fn core_saved_fit_result(
    beta: Array1<f64>,
    lambdas: Array1<f64>,
    standard_deviation: f64,
    beta_covariance: Option<Array2<f64>>,
    beta_covariance_corrected: Option<Array2<f64>>,
    summary: SavedFitSummary,
) -> Result<UnifiedFitResult, String> {
    // Saved models are part of the stable inference contract. Reject non-finite
    // values at construction time so JSON cannot silently encode them as null.
    let summary = summary
        .validated()
        .map_err(|error| format!("saved fit summary metrics are invalid: {error}"))?;
    validate_all_finite("fit_result.beta", beta.iter().copied())
        .expect("core_saved_fit_result called with non-finite beta");
    validate_all_finite("fit_result.lambdas", lambdas.iter().copied())
        .expect("core_saved_fit_result called with non-finite lambdas");
    // Saved-model contract: fit_result.standard_deviation is residual
    // standard deviation sigma for Gaussian identity models and the
    // response-scale summary paired with explicit likelihood-scale metadata
    // for non-Gaussian models.
    ensure_finite_scalar("fit_result.standard_deviation", standard_deviation)
        .expect("core_saved_fit_result called with non-finite standard_deviation");
    if let Some(cov) = beta_covariance.as_ref() {
        validate_all_finite("fit_result.beta_covariance", cov.iter().copied())
            .expect("core_saved_fit_result called with non-finite beta_covariance");
    }
    if let Some(cov) = beta_covariance_corrected.as_ref() {
        validate_all_finite("fit_result.beta_covariance_corrected", cov.iter().copied())
            .expect("core_saved_fit_result called with non-finite beta_covariance_corrected");
    }
    {
        // rho IS the canonical coordinate; lambda is derived from it, not the
        // other way round.
        //
        // `UnifiedFitResult` validates `lambda == exp(rho)` BIT-FOR-BIT
        // (`log_lambdas_match_lambdas` compares `to_bits()`), which encodes the
        // REML convention: the outer optimizer moves rho and lambda follows.
        // Deriving `rho = ln(lambda)` and then handing back the ORIGINAL lambda
        // violates that for almost every value, because `exp(ln(x)) != x` in
        // floating point -- `ln(1e-3)` round-trips to `0.0009999999999999998`,
        // one ulp off. Every saved fit built through here therefore failed with
        //
        //   UnifiedFitResult log_lambdas must equal ln(lambdas) elementwise
        //
        // Canonicalising through rho makes the invariant hold by construction
        // instead of by luck. The cost is at most one ulp on a lambda that was
        // itself read back from a serialized decimal, and the alternative --
        // loosening the validator to a tolerance -- would drop the exactness
        // the rest of the pipeline relies on to round-trip rho.
        if let Some(bad) = lambdas.iter().copied().find(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(format!(
                "saved fit carries a smoothing strength {bad} that is not finite and positive; a \
                 strength is exp(rho), so no rho reproduces it — refusing to floor it"
            ));
        }
        let log_lambdas = lambdas.mapv(f64::ln);
        // `checked_exp_log_strength` is a domain check followed by plain
        // `rho.exp()`, so this is bit-identical to what the validator computes
        // -- and `gam-problem` is not a dependency of this crate.
        let lambdas = log_lambdas.mapv(f64::exp);
        // Do not export a synthetic/placeholder Hessian here. Saved fits built
        // from externally supplied summary/covariance data may provide covariance
        // for prediction, but HMC whitening requires an explicit upstream
        // penalized Hessian from the fitter itself.
        let covariance_conditional = beta_covariance;
        let covariance_corrected = beta_covariance_corrected;
        // A payload written before the criterion could be absent carries `0.0`
        // here when the reconstruction lands on the exact-fit boundary. That is
        // the placeholder, not a criterion — drop it rather than hand it to a
        // constructor that (rightly) refuses one, which is exactly the
        // normalization `UnifiedFitResult::reml_score` performs at read time
        // for the same legacy state (#2595).
        let reml_score = summary.reml_score.filter(|_| {
            !gam::estimate::is_zero_dispersion_boundary(
                summary.likelihood_family.as_ref(),
                summary.likelihood_scale,
                standard_deviation,
            )
        });
        let penalized_objective = reml_score;
        UnifiedFitResult::try_from_parts(gam::estimate::UnifiedFitResultParts {
            blocks: vec![gam::estimate::FittedBlock {
                beta: beta.clone(),
                role: gam::estimate::BlockRole::Mean,
                edf: 0.0,
                lambdas: lambdas.clone(),
            }],
            training_sample_size: summary.training_sample_size,
            training_response_fingerprint: None,
            log_lambdas,
            lambdas,
            likelihood_family: summary.likelihood_family,
            likelihood_scale: summary.likelihood_scale,
            log_likelihood_normalization: summary.log_likelihood_normalization,
            log_likelihood: summary.log_likelihood,
            deviance: summary.deviance,
            reml_score,
            stable_penalty_term: summary.stable_penalty_term,
            penalized_objective,
            // A fit reconstructed from a saved-model summary performed no device
            // (GPU) execution in this process — it was deserialized from disk —
            // so the device-use flag is false. `SavedFitSummary` does not persist
            // this field; it is a property of the original fit run, not the saved
            // artifact.
            outer_iterations: summary.iterations,
            // Saved reconstruction obeys the same strict inner convergence
            // authority as live assembly. A stalled/exhausted status remains a
            // checkpoint and cannot be reinterpreted as a model while loading.
            outer_converged: summary.pirls_status.is_converged(),
            outer_gradient_norm: Some(summary.finalgrad_norm),
            standard_deviation,
            covariance_conditional,
            covariance_corrected,
            inference: None,
            fitted_link: FittedLinkState::Standard(None),
            geometry: None,
            block_states: Vec::new(),
            pirls_status: summary.pirls_status,
            max_abs_eta: summary.max_abs_eta,
            constraint_kkt: None,
            artifacts: gam::estimate::FitArtifacts {
                pirls: None,
                // Restore the outer-stationarity certificate the live fit carried
                // so `UnifiedFitResult::try_from_parts` reconstructs the same
                // `Analytic` convergence evidence. Dropping it here made the gate
                // reject every location-scale fit that ran outer iterations.
                criterion_certificate: summary.criterion_certificate,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .map_err(|error| format!("saved fit metrics are invalid: {error}"))
    }
}

// The generative dispersion picker `family_noise_parameter` lived here as a
// third divergent copy; it now lives once in `gam::generative` and the live
// `gam generate` path (`run_sample_generate_report`) calls it directly. See the
// doc comment there for the per-family rationale (#1124).

#[derive(Clone)]
pub(crate) struct SavedFitSummary {
    /// Original training rows, carried through compact saved-fit
    /// materialization without consulting optional working geometry.
    pub(crate) training_sample_size: usize,
    pub(crate) likelihood_family: Option<LikelihoodSpec>,
    pub(crate) likelihood_scale: LikelihoodScaleMetadata,
    pub(crate) log_likelihood_normalization: LogLikelihoodNormalization,
    pub(crate) log_likelihood: f64,
    pub(crate) iterations: usize,
    pub(crate) finalgrad_norm: f64,
    pub(crate) pirls_status: gam::pirls::PirlsStatus,
    pub(crate) deviance: f64,
    pub(crate) stable_penalty_term: f64,
    pub(crate) max_abs_eta: f64,
    /// The fit's REML/LAML criterion, or `None` when the fit has none at all
    /// (an exactly-interpolating Gaussian fit; see
    /// `UnifiedFitResult::reml_score`). Serialized as `null` in that case, and
    /// the reconstructed fit carries the same absence rather than a zero
    /// (#2595).
    pub(crate) reml_score: Option<f64>,
    /// Analytic outer-stationarity certificate proving the smoothing coordinate
    /// converged. `None` only when the fit ran no outer iterations (fixed-λ);
    /// whenever the fit optimized ρ this must carry the live certificate so the
    /// reconstructed `UnifiedFitResult` clears the assembly gate in
    /// `result_types.rs` instead of being rejected as non-stationary.
    pub(crate) criterion_certificate: Option<gam::estimate::OuterCriterionCertificate>,
}

impl SavedFitSummary {
    fn validated(self) -> Result<Self, String> {
        if self.training_sample_size == 0 {
            return Err("fit_result.training_sample_size must be positive".to_string());
        }
        ensure_finite_scalar("fit_result.log_likelihood", self.log_likelihood)?;
        ensure_finite_scalar("fit_result.finalgrad_norm", self.finalgrad_norm)?;
        ensure_finite_scalar("fit_result.deviance", self.deviance)?;
        ensure_finite_scalar("fit_result.stable_penalty_term", self.stable_penalty_term)?;
        ensure_finite_scalar("fit_result.max_abs_eta", self.max_abs_eta)?;
        if let Some(reml_score) = self.reml_score {
            ensure_finite_scalar("fit_result.reml_score", reml_score)?;
        }
        Ok(self)
    }
}

use gam::estimate::{ensure_finite_scalar, validate_all_finite};

pub(crate) fn compact_saved_multiblock_fit_result(
    blocks: Vec<gam::estimate::FittedBlock>,
    lambdas: Array1<f64>,
    standard_deviation: f64,
    beta_covariance: Option<Array2<f64>>,
    beta_covariance_corrected: Option<Array2<f64>>,
    geometry: Option<gam::estimate::FitGeometry>,
    summary: SavedFitSummary,
) -> Result<UnifiedFitResult, String> {
    let total: usize = blocks.iter().map(|block| block.beta.len()).sum();
    let mut beta = Array1::zeros(total);
    let mut offset = 0;
    for block in &blocks {
        let width = block.beta.len();
        beta.slice_mut(s![offset..offset + width])
            .assign(&block.beta);
        offset += width;
    }
    let mut fit_result = core_saved_fit_result(
        beta,
        lambdas,
        standard_deviation,
        beta_covariance,
        beta_covariance_corrected,
        summary,
    )?;
    fit_result.blocks = blocks;
    if let Some(geom) = geometry {
        if let Some(inf) = fit_result.inference.as_mut() {
            inf.penalized_hessian = geom.penalized_hessian.clone();
        }
        fit_result.geometry = Some(geom);
    }
    fit_result
        .validate_numeric_finiteness()
        .expect("compact saved fit materialization violated fitted-result invariants");
    Ok(fit_result)
}
}
use saved_fit_fixtures::{SavedFitSummary, compact_saved_multiblock_fit_result, core_saved_fit_result};

fn test_saved_linkwiggle_design(
    q0: &Array1<f64>,
    model: &SavedModel,
) -> Result<Option<Array2<f64>>, String> {
    test_saved_linkwiggle_basis(q0, model, BasisOptions::value())
}

fn test_saved_linkwiggle_basis(
    q0: &Array1<f64>,
    model: &SavedModel,
    basis_options: BasisOptions,
) -> Result<Option<Array2<f64>>, String> {
    match model.saved_link_wiggle()? {
        None => Ok(None),
        Some(runtime) => {
            runtime.derivative_q0(q0)?;
            runtime
                .constrained_basis(q0, basis_options)
                .map(Some)
                .map_err(String::from)
        }
    }
}

fn test_saved_linkwiggle_derivative_q0(
    q0: &Array1<f64>,
    model: &SavedModel,
) -> Result<Array1<f64>, String> {
    match model.saved_link_wiggle()? {
        Some(runtime) => runtime.derivative_q0(q0).map_err(String::from),
        None => Ok(Array1::ones(q0.len())),
    }
}

fn empty_termspec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    }
}

fn saved_fit_summary_fixture() -> SavedFitSummary {
    SavedFitSummary {
        training_sample_size: 1,
        likelihood_family: Some(LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        )),
        likelihood_scale: LikelihoodScaleMetadata::ProfiledGaussian,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: 0.0,
        iterations: 0,
        finalgrad_norm: 0.0,
        pirls_status: gam::pirls::PirlsStatus::Converged,
        deviance: 0.0,
        stable_penalty_term: 0.0,
        max_abs_eta: 0.0,
        reml_score: Some(0.0),
        // A CONVERGED summary, which is what every user of this fixture means
        // by it. SPEC 20 -- "a fit object must only ever come from a converged
        // optimization" -- is enforced by the sealed constructor, and
        // `core_saved_fit_result_preserves_summary_metrics` says so in as many
        // words: "a non-converged saved summary is unrepresentable now ... pin
        // that a CONVERGED summary mints".
        //
        // With `criterion_certificate: None` this fixture was not that. Any
        // test that set `iterations > 0` on it described a fit whose outer loop
        // ran and produced no stationarity proof, and assembly refused it with
        // "Fit assembly rejected a non-converged optimization state: inner
        // status Converged, outer status outer iterations ran without an
        // analytic stationarity certificate". The gate is right; the fixture
        // was contradicting the thing it exists to represent.
        criterion_certificate: Some(gam::estimate::OuterCriterionCertificate {
            stationarity: gam::estimate::OuterStationarityCertificate::AnalyticGradient {
                grad_norm: 1e-8,
                projected_grad_norm: 1e-8,
                bound: 1e-4,
                rung: gam::model_types::CertifiedRung {
                    label: "solver-band".to_string(),
                    derived_standard: false,
                },
            },
            curvature: gam::model_types::CurvatureEvidence::Measured { psd: true },
            lambdas_railed: Vec::new(),
            railed_facts: Vec::new(),
            newton_polish: None,
            curvature_floor: None,
            criterion_error: None,
            value_band: None,
        }),
    }
}

/// The dense coefficient covariance a prediction from `model` applies.
fn covariance_from_model(
    model: &SavedModel,
    mode: InferenceCovarianceMode,
) -> Result<Array2<f64>, String> {
    let fit = model.fit_result.as_ref().ok_or("the model has no fit")?;
    let label = "saved-model prediction";
    let backend = gam_predict::reported_covariance(fit, fit.beta.len(), mode, label)
        .map_err(|error| error.to_string())?;
    backend.apply_columns(&Array2::<f64>::eye(backend.nrows()))
}

fn csv_header(path: impl AsRef<std::path::Path>) -> String {
    let text = fs::read_to_string(path).expect("read csv");
    text.lines().next().unwrap_or("").to_string()
}

fn csv_column(path: impl AsRef<std::path::Path>, column: &str) -> Vec<f64> {
    let mut reader = csv::Reader::from_path(path).expect("open csv");
    let header = reader.headers().expect("csv header").clone();
    let at = header
        .iter()
        .position(|name| name == column)
        .unwrap_or_else(|| panic!("no `{column}` column in {header:?}"));
    reader
        .records()
        .map(|row| {
            let row = row.expect("csv row");
            row[at].parse().unwrap_or_else(|e| panic!("`{column}` should parse: {e}"))
        })
        .collect()
}

fn csv_value_at(path: impl AsRef<std::path::Path>, row: usize, column: &str) -> f64 {
    csv_column(path, column)[row]
}

/// Six delayed-entry rows. The earliest entry is 10 and the median exit is 80.
const SURVIVAL_CSV: &str = "entry,exit,event,x\n10,15,1,-0.8\n20,35,0,0.4\n40,60,1,-0.2\n\
                            80,100,0,0.7\n120,150,1,0.1\n160,220,1,-0.5\n";

const MARGINAL_SLOPE_CSV: &str = "x,z,y\n-1.4,-1.2816,0\n-1.1,-0.8416,0\n-0.9,-0.5244,0\n\
     -0.6,-0.2533,0\n-0.3,0.0000,1\n0.0,0.2533,0\n0.2,0.5244,1\n0.5,0.8416,1\n\
     0.8,1.2816,1\n1.0,-0.5244,0\n1.2,0.5244,1\n1.4,0.8416,1\n";

const CORRECTED: [&str; 2] = ["--covariance-mode", "corrected"];

/// `gam ARGUMENTS...` through the real parser, so every default is the command's own.
fn parse_cli(arguments: &[&str]) -> Result<Command, String> {
    let cli = Cli::try_parse_from([&["gam"][..], arguments].concat());
    cli.map(|cli| cli.command).map_err(|e| e.to_string())
}

fn run_cli(arguments: &[&str]) -> Result<(), String> {
    let result = match parse_cli(arguments)? {
        Command::Fit(args) => run_fit(args),
        Command::Predict(args) => run_predict(args),
        Command::PartialEffect(args) => run_partial_effect(args),
        Command::Generate(args) => run_generate(args),
        _ => panic!("this command is not used here"),
    };
    result.map_err(|error| error.to_string())
}

/// A directory with the training table `train.csv`, and what `gam` makes from it.
struct Workspace(tempfile::TempDir);

impl Workspace {
    fn new(train: &str) -> Self {
        let work = Self(tempdir().expect("tempdir"));
        work.write("train.csv", train);
        work
    }

    fn path(&self, name: &str) -> String {
        self.0.path().join(name).to_str().expect("UTF-8 path").to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        let path = self.path(name);
        fs::write(&path, text).expect("write test file");
        path
    }

    fn fit(&self, formula: &str, options: &[&str]) -> Result<SavedModel, String> {
        self.fit_with(&[&[formula][..], options].concat())
    }

    /// Fit from a `--request` document, which carries the formula and every setting.
    fn fit_request(&self, formula: &str, config: &str) -> Result<SavedModel, String> {
        let document = format!(
            r#"{{"schema":"gam.fit-request","schema_version":1,"formula":"{formula}","config":{config}}}"#
        );
        self.fit_with(&["--request", &self.write("request.json", &document)])
    }

    fn fit_with(&self, arguments: &[&str]) -> Result<SavedModel, String> {
        let (train, model) = (self.path("train.csv"), self.path("model.json"));
        run_cli(&[&["fit", train.as_str(), "--out", model.as_str()][..], arguments].concat())?;
        SavedModel::load_from_path(std::path::Path::new(&model)).map_err(|e| e.to_string())
    }

    /// Predict the table `data` with the last model. Returns the path of the output.
    fn predict(&self, data: &str, options: &[&str]) -> Result<String, String> {
        let (model, data, out) = (self.path("model.json"), self.path(data), self.path("pred.csv"));
        let fixed = ["predict", model.as_str(), data.as_str(), "--out", out.as_str()];
        run_cli(&[&fixed[..], options].concat())?;
        Ok(out)
    }
}

#[test]
fn cli_fit_request_replaces_formula_and_scientific_flags() {
    let cli = Cli::try_parse_from([
        "gam",
        "fit",
        "train.csv",
        "--request",
        "request.json",
        "--out",
        "model.json",
    ])
    .expect("request mode should require only DATA, --request, and --out");
    let Command::Fit(args) = cli.command else {
        panic!("expected fit command");
    };
    assert_eq!(args.request, Some(PathBuf::from("request.json")));
    assert_eq!(args.formula_positional, None);

    for conflicting_args in [
        vec!["y ~ x"],
        vec!["--family", "auto"],
    ] {
        let mut argv = vec![
            "gam",
            "fit",
            "train.csv",
            "--request",
            "request.json",
            "--out",
            "model.json",
        ];
        argv.extend(conflicting_args);
        assert!(
            Cli::try_parse_from(argv).is_err(),
            "request mode must reject formula/scientific flag overlays"
        );
    }
}

/// #2631: the CLI and the engine must resolve the SAME baseline time anchor for
/// the same formula, data and config.
///
/// This is the issue's title as an assertion. `run_survival` used to carry its
/// own copy of the anchor rule that promoted the robust interior anchor for
/// marginal-slope only, while `materialize_survival` promoted it for any
/// left-truncated dataset — so on this fixture the CLI centered a location-scale
/// fit at the earliest entry (10) and `fit_from_formula` centered it at the
/// median exit (80). Both were internally consistent, which is exactly why
/// nothing caught it: the fits simply differed.
///
/// The fixture is chosen so the two candidate anchors are far apart and the
/// median exit is exact: entries all delayed (min 10), six exits whose two
/// central values are 60 and 100, so the median exit is 80.
#[test]
fn cli_and_engine_agree_on_the_left_truncated_survival_anchor_2631() {
    const EARLIEST_ENTRY: f64 = 10.0;
    const MEDIAN_EXIT: f64 = 80.0;
    let work = Workspace::new(SURVIVAL_CSV);
    let formula = "Surv(entry, exit, event) ~ x";

    // ── Engine arm: the same request through `materialize`, which is what
    // `fit_from_formula` and the Python FFI use.
    let dataset = load_dataset_projected(
        std::path::Path::new(&work.path("train.csv")),
        &["entry", "exit", "event", "x"].map(String::from),
    )
    .expect("load left-truncated dataset");
    let engine_config = gam::families::fit_orchestration::FitConfig {
        survival_likelihood: Some("location-scale".to_string()),
        ..gam::families::fit_orchestration::FitConfig::default()
    }
    .resolve()
    .expect("resolve engine fit config");
    let materialized =
        gam::families::fit_orchestration::materialize(formula, &dataset, &engine_config)
            .expect("engine materialization");
    let engine_anchor = materialized
        .survival_time_basis
        .expect("a survival materialization must carry its realised time basis")
        .anchor;

    // ── CLI arm: the same request through `run_fit`, which fits `Surv(...)` through that service.
    let cli_anchor = work
        .fit(formula, &["--survival-likelihood", "location-scale"])
        .expect("left-truncated location-scale fit")
        .survival_time_anchor
        .expect("a saved survival model must carry its time anchor");

    assert!(
        (cli_anchor - engine_anchor).abs() <= 1e-12,
        "the CLI and the engine must resolve the same survival time anchor for \
         identical inputs; CLI got {cli_anchor}, engine got {engine_anchor}"
    );
    assert!(
        (engine_anchor - MEDIAN_EXIT).abs() <= 1e-12,
        "left-truncated data must anchor at the robust median exit \
         ({MEDIAN_EXIT}), got {engine_anchor}"
    );
    assert!(
        (cli_anchor - EARLIEST_ENTRY).abs() > 1.0,
        "the CLI must not fall back to the earliest entry ({EARLIEST_ENTRY}) — \
         that is the #2631 divergence"
    );
}

/// gam#2926: a `--request` document's `latent_measure` must reach the Bernoulli
/// marginal-slope fit, and the saved model must record the law the fit consumed
/// under that spelling's own label. `latent_measure` has no CLI flag, so the
/// document is the only way to request one.
#[test]
fn cli_request_document_latent_measure_reaches_the_marginal_slope_fit_2926() {
    fn unit(state: &mut u64) -> f64 {
        (gam::utils::splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
    }
    let rows = 240;
    let mut csv = String::from("y,z,x\n");
    let mut state = 0x2926_C11E_0000_0001_u64;
    for row in 0..rows {
        let x = -1.5 + 3.0 * (row as f64 + 0.5) / rows as f64;
        let u1 = unit(&mut state).max(f64::MIN_POSITIVE);
        let u2 = unit(&mut state);
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let probability = gam::probability::normal_cdf(-0.2 + 0.5 * x + 0.6 * z);
        let y = u8::from(unit(&mut state) < probability);
        csv.push_str(&format!("{y},{z},{x}\n"));
    }
    let work = Workspace::new(&csv);

    for (latent_measure, label) in [
        ("global-empirical", "requested-global-empirical"),
        ("conditional-location-scale", "conditional-location-scale"),
    ] {
        let config = format!(
            r#"{{"family":"bernoulli-marginal-slope","z_column":"z","slope_formula":"1","latent_measure":"{latent_measure}"}}"#
        );
        let saved = work
            .fit_request("y ~ x", &config)
            .unwrap_or_else(|e| panic!("latent_measure={latent_measure}: {e}"));
        let consumed = saved
            .latent_law_consumed
            .as_ref()
            .expect("a saved marginal-slope model must record the latent law it consumed");
        assert_eq!(
            consumed.label(),
            label,
            "a --request document's latent_measure={latent_measure} must reach the fit"
        );
    }
}

/// The routes must read the resolved configuration. Several once read the flags,
/// which conflict with `--request`, so a request document lost those settings or got
/// past the refusal that the same flags met. Each refusal comes before any fitting.
#[test]
fn cli_flags_and_request_documents_meet_the_same_refusals() {
    let gaussian = "x,y\n-1.0,0.2\n-0.5,0.4\n0.0,0.9\n0.5,1.1\n1.0,1.6\n1.5,2.0\n";
    let classes = "x,class\n-1.0,a\n0.0,b\n1.0,c\n-0.5,a\n0.5,b\n1.5,c\n";
    let slope_smooth = "1 + s(z, bs=duchon, centers=6)";
    let cases: [(&str, &str, &[&str], &str, &[&str]); 5] = [
        (
            MARGINAL_SLOPE_CSV,
            "y ~ x + z",
            &["--slope-formula", "1", "--z-column", "z"],
            r#"{"slope_formula":"1","z_column":"z"}"#,
            &["reserves z column 'z'", "main formula"],
        ),
        (
            MARGINAL_SLOPE_CSV,
            "y ~ x",
            &["--slope-formula", slope_smooth, "--z-column", "z"],
            r#"{"slope_formula":"1 + s(z, bs=duchon, centers=6)","z_column":"z"}"#,
            &["reserves z column 'z'", "slope_formula"],
        ),
        (
            classes,
            "class ~ x",
            &["--family", "multinomial", "--firth"],
            r#"{"family":"multinomial","firth":true}"#,
            &["manual firth is not accepted for the multinomial family"],
        ),
        (
            gaussian,
            "y ~ x",
            &["--baseline-target", "weibull"],
            r#"{"baseline_target":"weibull"}"#,
            &["read only by the survival fit path"],
        ),
        (
            SURVIVAL_CSV,
            "Surv(entry, exit, event) ~ x",
            &["--family", "gaussian"],
            r#"{"family":"gaussian"}"#,
            &["conflicts with a Surv(...) response"],
        ),
    ];
    for (train, formula, flags, config, expected) in cases {
        let work = Workspace::new(train);
        for (source, result) in [
            ("flags", work.fit(formula, flags)),
            ("request", work.fit_request(formula, config)),
        ] {
            let refusal = result.map(|_| ()).expect_err("the settings must be refused");
            for text in expected {
                assert!(refusal.contains(text), "{formula} from {source}: {refusal}");
            }
        }
    }
}

#[test]
fn cli_predict_noise_with_explicit_probit_keeps_binomial_probit_base_link() {
    let train = "x1,x2,y
-2.0,-1.2,0
-1.7,0.4,0
-1.5,-0.7,0
-1.2,1.1,1
-1.0,-0.3,0
\
                 -0.8,0.9,0
-0.5,-1.1,1
-0.2,0.2,0
0.0,-0.8,1
0.3,1.0,0
0.5,-0.4,1
\
                 0.7,0.6,1
0.9,-1.3,0
1.1,0.3,1
1.4,-0.2,1
1.8,1.2,1
";
    let saved = Workspace::new(train)
        .fit("y ~ x1 + link(type=probit)", &["--predict-noise", "x2"])
        .expect("explicit probit location-scale fit");
    assert_eq!(
        saved.link.as_ref(),
        Some(&InverseLink::Standard(StandardLink::Probit))
    );
    match &saved.family_state {
        FittedFamily::LocationScale {
            likelihood,
            base_link,
        } => {
            assert_eq!(*likelihood, LikelihoodSpec::binomial_probit());
            assert!(matches!(
                base_link.as_ref(),
                Some(InverseLink::Standard(StandardLink::Probit))
            ));
        }
        other => panic!("expected location-scale family state, got {other:?}"),
    }
}

/// The covariance a fit saves is what the default prediction integrates over and
/// what a band needs, so both must work on the saved model. The band is there only on
/// request (#2136).
#[test]
fn cli_fit_saves_covariance_so_default_predict_succeeds() {
    let binomial = "x1,x2,y\n-1.0,-0.5,0\n-0.8,0.2,0\n-0.3,-0.1,0\n0.1,0.0,0\n0.4,0.2,1\n\
                    0.8,0.5,1\n1.1,0.9,1\n1.4,1.0,1\n";
    let slope = ["--slope-formula", "1", "--z-column", "z"];
    let cases: [(&str, &str, &[&str]); 3] = [
        (binomial, "y ~ x1 + x2", &[]),
        (binomial, "y ~ x1 + x2 + link(type=logit)", &["--firth"]),
        (MARGINAL_SLOPE_CSV, "y ~ x", &slope),
    ];
    for (train, formula, options) in cases {
        let work = Workspace::new(train);
        let saved = work
            .fit(formula, options)
            .unwrap_or_else(|e| panic!("`{formula}` {options:?} failed: {e}"));
        let fit = saved.fit_result.as_ref().expect("fit_result should be saved");
        assert!(
            fit.beta_covariance().is_some() || fit.beta_covariance_corrected().is_some(),
            "`{formula}` {options:?} saved no covariance"
        );
        let table = work.predict("train.csv", &CORRECTED).expect("default predict");
        let header = csv_header(&table);
        if train == MARGINAL_SLOPE_CSV {
            // An event probability, with the plug-in published by name (#2670) and the
            // score derivatives integrated over the same posterior nodes.
            assert!(saved.payload().latent_z_normalization.is_some());
            assert_eq!(
                header,
                "linear_predictor,mean_plugin,mean,mean_score_derivative,\
                 probit_score_derivative"
            );
            continue;
        }
        assert!(header.contains("mean"), "no point column: {header}");
        let banded = [&CORRECTED[..], &["--uncertainty"]].concat();
        let table = work.predict("train.csv", &banded).expect("predict with a band");
        let header = csv_header(&table);
        for column in [
            "posterior_mean",
            "posterior_mean_standard_error",
            "posterior_mean_lower",
            "posterior_mean_upper",
        ] {
            assert!(header.contains(column), "no {column}: {header}");
        }
    }
}

/// The covariance the CLI recovers from a saved one-coefficient binomial fit that
/// carries its penalized Hessian `[[2]]` and no covariance.
fn covariance_of_hessian_only_model(
    constrained_posterior: Option<gam::solver::constrained_posterior::ConstrainedPosteriorGeometry>,
) -> f64 {
    let td = tempdir().expect("tempdir");
    let model_path = td.path().join("model.json");
    let fit_result = gam::estimate::UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks: vec![FittedBlock {
            beta: array![0.25],
            role: BlockRole::Mean,
            edf: 0.0,
            lambdas: Array1::zeros(0),
        }],
        training_sample_size: 12,
        training_response_fingerprint: None,
        log_lambdas: Array1::zeros(0),
        lambdas: Array1::zeros(0),
        likelihood_family: Some(LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::Standard(StandardLink::Logit),
        )),
        likelihood_scale: LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
        log_likelihood_normalization: LogLikelihoodNormalization::UserProvided,
        log_likelihood: -1.0,
        deviance: 2.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(1.0),
        outer_iterations: 0,
        outer_converged: true,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: None,
        covariance_corrected: None,
        inference: None,
        fitted_link: FittedLinkState::Standard(None),
        geometry: Some(FitGeometry {
            coefficient_gauge: Gauge::identity(&[1]),
            penalized_hessian: array![[2.0]].into(),
            constrained_posterior,
            working: None,
        }),
        block_states: Vec::new(),
        pirls_status: gam::pirls::PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: Default::default(),
        inner_cycles: 0,
    })
    .expect("construct hessian-only fit result");

    let mut payload = FittedModelPayload::new(
        "y ~ x".to_string(),
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit),
            ),
            link: Some(StandardLink::Logit),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "binomial-logit".to_string(),
    );
    payload.fit_result = Some(fit_result);
    payload.data_schema = Some(DataSchema {
        columns: vec![
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
            SchemaColumn {
                name: "y".to_string(),
                kind: ColumnKindTag::Binary,
                levels: Vec::new(),
            },
        ],
    });
    payload.set_training_feature_metadata(
        vec!["x".to_string(), "y".to_string()],
        vec![(0.0, 1.0), (0.0, 1.0)],
    );
    payload.resolved_termspec = Some(empty_termspec());

    let model = SavedModel::from_payload(payload);
    model.save_to_path(&model_path).expect("hessian-only nonlinear model should save");
    let loaded = SavedModel::load_from_path(&model_path).expect("reload hessian-only model");
    let covariance = covariance_from_model(&loaded, InferenceCovarianceMode::Conditional)
        .expect("recover covariance from saved penalized Hessian");
    assert_eq!(covariance.dim(), (1, 1));
    covariance[[0, 0]]
}

/// #2385: the CLI's Hessian-only covariance fallback must report the covariance
/// of the **truncated** posterior, not the ambient Gaussian's.
///
/// The fixture makes the inequality maximally ACTIVE rather than merely present:
/// one coefficient, `H = [[2]]` so the ambient `Σ = φ·H⁻¹ = 1/2`, and the single
/// row `β ≥ 0.25` placed exactly at the ambient centre `β_unc = 0.25`. The
/// truncated posterior is then the half-normal on `[0.25, ∞)` built from
/// `N(0.25, 1/2)`, whose variance is the closed form `Σ·(1 − 2/π)` — an
/// analytic reference this test does not obtain from the code under test.
///
/// This is the case an interval on an active face gets wrong in the direction
/// that matters: the ambient `1/2` is 2.75× the truncated variance, so an
/// interval built from it is far too wide and its lower endpoint crosses the
/// very wall the fit was constrained by. The bare
/// factorized Hessian passes no correction and returns exactly the ambient `0.5`.
#[test]
fn hessian_only_saved_model_reports_the_truncated_covariance_on_an_active_face() {
    use gam::pirls::LinearInequalityConstraints;
    use gam::solver::constrained_posterior::{
        ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
    };

    // Σ = φ·H⁻¹ with φ = 1 (Binomial: the IRLS weight already carries the
    // dispersion), so the ambient posterior variance is exactly 1/2.
    let ambient = array![[0.5]];
    let center = array![0.25];
    let constraints = LinearInequalityConstraints::new(array![[1.0]], array![0.25])
        .expect("build the active constraint row");
    let correction =
        constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
            .expect("build the truncation correction")
            .unwrap_or_else(|| {
                panic!(
                    "a row whose wall sits exactly at the ambient centre must be retained; \
             a `None` correction here would make this test pass by absence"
                )
            });
    // Guard the fixture itself: the face is retained AND it removes variance.
    assert_eq!(
        correction.rows,
        vec![0],
        "the single constraint row must be the retained face"
    );
    assert!(
        correction.removed_normal_variance[[0, 0]] > 0.0,
        "an active face must remove normal-coordinate variance, got {:?}",
        correction.removed_normal_variance
    );

    let variance = covariance_of_hessian_only_model(Some(
        ConstrainedPosteriorGeometry::with_moments(
            constraints,
            array![0.25],
            center,
            Some(correction),
        ),
    ));

    // Closed form for the half-normal on [0.25, ∞) obtained from N(0.25, 1/2).
    let expected = 0.5 * (1.0 - 2.0 / std::f64::consts::PI);
    let relative = (variance - expected).abs() / expected;
    assert!(
        relative < 2e-3,
        "truncated posterior variance on an active face should be {expected:.9e} \
         (the ambient 0.5 is 2.75x too wide and puts the interval's lower endpoint \
         through the constraint wall), got {:.9e} (relative {relative:.3e})",
        variance
    );
    assert!(
        variance < 0.4,
        "the reported covariance must be strictly narrower than the ambient 0.5; \
         got {:.9e}, which is the untruncated Gaussian",
        variance
    );
}

/// #1571: a link with parameters optimizes them in one outer vector with the log
/// smoothing parameters. A guard after convergence passed that whole vector on as
/// smoothing parameters, and the fit aborted with "Lambda count mismatch". The guard is
/// gone (#3536); the split of the vector still has to be right. The second formula has
/// no smoothing parameter at all.
#[test]
fn cli_binomial_links_with_parameters_fit_1571() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/bug_hunt_sas_link_cap_guard.csv"
    );
    let work = Workspace::new(&fs::read_to_string(fixture).expect("read the committed fixture"));
    for formula in ["y ~ s(x) + link(type=sas)", "y ~ x + link(type=beta-logistic)"] {
        let saved = work.fit(formula, &[]).unwrap_or_else(|e| panic!("`{formula}` failed: {e}"));
        assert!(saved.fit_result.is_some(), "`{formula}` saved no fit result");
    }
}

fn test_payload(
    formula: impl Into<String>,
    family_state: FittedFamily,
    family: impl Into<String>,
) -> FittedModelPayload {
    let mut payload = FittedModelPayload::new(
        formula.into(),
        family_state,
        family.into(),
    );
    payload.data_schema = Some(DataSchema { columns: vec![] });
    payload
}

/// Standardized-units σ floor saved with the intercept-only Gaussian
/// location-scale fixture (a fitted model derives it from the response's
/// recording grid; the fixture has no training response, so it pins one).
const INTERCEPT_ONLY_GAUSSIAN_SIGMA_FLOOR: f64 = 0.01;

fn intercept_only_gaussian_location_scale_model(
    beta_mu: f64,
    beta_log_sigma: f64,
    response_scale: f64,
) -> SavedModel {
    let fit_result = compact_saved_multiblock_fit_result(
        vec![
            gam::estimate::FittedBlock {
                beta: array![beta_mu],
                role: BlockRole::Location,
                edf: 1.0,
                lambdas: Array1::zeros(0),
            },
            gam::estimate::FittedBlock {
                beta: array![beta_log_sigma],
                role: BlockRole::Scale,
                edf: 1.0,
                lambdas: Array1::zeros(0),
            },
        ],
        Array1::zeros(0),
        1.0,
        None,
        None,
        None,
        saved_fit_summary_fixture(),
    ).expect("saved fit reconstruction");
    let mut payload = test_payload(
        "y ~ 1",
        FittedFamily::LocationScale {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            base_link: None,
        },
        "gaussian-location-scale",
    );
    payload.fit_result = Some(fit_result);
    payload.formula_noise = Some("1".to_string());
    payload.gaussian_response_scale = Some(response_scale);
    payload.gaussian_sigma_floor = Some(INTERCEPT_ONLY_GAUSSIAN_SIGMA_FLOOR);
    payload.set_training_feature_metadata(vec![], vec![]);
    payload.resolved_termspec = Some(empty_termspec());
    payload.resolved_termspec_noise = Some(empty_termspec());
    SavedModel::from_payload(payload)
}

fn intercept_only_binomial_location_scale_model(
    beta_t: f64,
    beta_ls: f64,
    covariance: Array2<f64>,
    beta_link_wiggle: Option<Vec<f64>>,
    wiggle_knots: Option<Vec<f64>>,
    wiggle_degree: Option<usize>,
) -> SavedModel {
    let mut blocks = vec![
        gam::estimate::FittedBlock {
            beta: array![beta_t],
            role: BlockRole::Location,
            edf: 1.0,
            lambdas: Array1::zeros(0),
        },
        gam::estimate::FittedBlock {
            beta: array![beta_ls],
            role: BlockRole::Scale,
            edf: 1.0,
            lambdas: Array1::zeros(0),
        },
    ];
    if let Some(beta_wiggle) = beta_link_wiggle.as_ref() {
        blocks.push(gam::estimate::FittedBlock {
            beta: Array1::from_vec(beta_wiggle.clone()),
            role: BlockRole::LinkWiggle,
            edf: beta_wiggle.len() as f64,
            lambdas: Array1::zeros(0),
        });
    }
    let fit_result = compact_saved_multiblock_fit_result(
        blocks,
        Array1::zeros(0),
        1.0,
        Some(covariance.clone()),
        Some(covariance),
        None,
        saved_fit_summary_fixture(),
    ).expect("saved fit reconstruction");
    let mut payload = test_payload(
        "y ~ 1",
        FittedFamily::LocationScale {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Probit),
            ),
            base_link: Some(InverseLink::Standard(StandardLink::Probit)),
        },
        "binomial-location-scale",
    );
    payload.fit_result = Some(fit_result);
    payload.link = Some(InverseLink::Standard(StandardLink::Probit));
    payload.formula_noise = Some("1".to_string());
    payload.linkwiggle_knots = wiggle_knots;
    payload.linkwiggle_degree = wiggle_degree;
    payload.set_training_feature_metadata(vec![], vec![]);
    payload.resolved_termspec = Some(empty_termspec());
    payload.resolved_termspec_noise = Some(empty_termspec());
    SavedModel::from_payload(payload)
}

fn posterior_mean_prediction_for_model(model: &SavedModel) -> f64 {
    let work = Workspace::new("unused\n0\n");
    model
        .save_to_path(std::path::Path::new(&work.path("model.json")))
        .expect("write saved model");
    let table = work.predict("train.csv", &CORRECTED).expect("predict binomial location-scale");
    csv_value_at(&table, 0, "posterior_mean")
}

fn mc_nonwiggle_posterior_mean(
    beta_t: f64,
    beta_ls: f64,
    cov: &Array2<f64>,
    draws: usize,
    seed: u64,
) -> f64 {
    assert_eq!(cov.dim(), (2, 2));
    let var_t = cov[[0, 0]].max(0.0);
    let var_ls = cov[[1, 1]].max(0.0);
    let cov_tl = cov[[0, 1]];
    let l11 = var_t.sqrt();
    let l21 = if l11 > 0.0 { cov_tl / l11 } else { 0.0 };
    let l22 = (var_ls - l21 * l21).max(0.0).sqrt();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut acc = 0.0;
    for _ in 0..draws {
        let z1: f64 = StandardNormal.sample(&mut rng);
        let z2: f64 = StandardNormal.sample(&mut rng);
        let t = beta_t + l11 * z1;
        let ls = beta_ls + l21 * z1 + l22 * z2;
        acc += gam::probability::normal_cdf(
            -t * gam::families::sigma_link::exp_sigma_inverse_from_eta_scalar(ls),
        );
    }
    acc / draws.max(1) as f64
}

fn mcwiggle_posterior_mean(
    beta_t: f64,
    beta_ls: f64,
    beta_link_wiggle: &[f64],
    cov_diag: &[f64],
    model: &SavedModel,
    draws: usize,
    seed: u64,
) -> f64 {
    assert_eq!(cov_diag.len(), 2 + beta_link_wiggle.len());
    let mut rng = StdRng::seed_from_u64(seed);
    let mut beta_draws = Array2::<f64>::zeros((draws, beta_link_wiggle.len()));
    let mut q0_draws = Array1::<f64>::zeros(draws);
    for i in 0..draws {
        let z_t: f64 = StandardNormal.sample(&mut rng);
        let z_ls: f64 = StandardNormal.sample(&mut rng);
        let t = beta_t + cov_diag[0].max(0.0).sqrt() * z_t;
        let ls = beta_ls + cov_diag[1].max(0.0).sqrt() * z_ls;
        q0_draws[i] = -t * gam::families::sigma_link::exp_sigma_inverse_from_eta_scalar(ls);
        for j in 0..beta_link_wiggle.len() {
            let zw: f64 = StandardNormal.sample(&mut rng);
            beta_draws[[i, j]] = beta_link_wiggle[j] + cov_diag[2 + j].max(0.0).sqrt() * zw;
        }
    }
    let wiggle_design = test_saved_linkwiggle_design(&q0_draws, model)
        .expect("wiggle design")
        .expect("wiggle model should produce basis");
    let mut acc = 0.0;
    for i in 0..draws {
        let q = q0_draws[i] + wiggle_design.row(i).dot(&beta_draws.row(i));
        acc += gam::probability::normal_cdf(q);
    }
    acc / draws.max(1) as f64
}

#[test]
fn cli_error_carries_the_typed_advice_of_a_duchon_smoothness_refusal() {
    // The Duchon admissibility message mentions "dimension=N" literally; the
    // advice comes from the variant, so no text lookalike can misroute it.
    let err = CliError::from(gam::estimate::EstimationError::BasisError(
        gam::basis::BasisError::duchon_smoothness_insufficient(
            "collision derivative phi^(2) psi triplet",
            2,
            16,
            1,
            8.0,
        ),
    ));
    let advice = err.advice().expect("a Duchon smoothness refusal carries advice");
    assert!(advice.contains("power"), "{advice}");
    assert!(advice.contains("at least 9"), "{advice}");
    assert!(err.to_string().contains("2*(p+s)=18"), "{err}");
}

#[test]
fn cli_error_carries_the_typed_advice_of_a_conditioning_refusal_and_none_for_bare_text() {
    let err = CliError::from(
        gam::estimate::EstimationError::PrefitRankDeficientDesignDetected {
            rank: 2,
            num_unpenalized_columns: 3,
            min_eigenvalue: 0.0,
            tolerance: 1e-12,
            column_indices: vec![2],
        },
    );
    let advice = err.advice().expect("a rank-deficiency refusal carries advice");
    assert!(advice.contains("constant"), "{advice}");
    assert!(advice.contains("[2]"), "{advice}");
    // A message with no typed identity is printed as it is, with no guessed
    // remediation — even when it happens to contain "dimension".
    let bare = CliError::from("design dimension=16 could not be assembled".to_string());
    assert!(bare.advice().is_none());
}

#[test]
fn warns_for_repeated_univariate_duchon_spatial_terms() {
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![
            SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "pc1".to_string(),
                basis: SmoothBasisSpec::Duchon {
                    feature_cols: vec![0],
                    spec: DuchonBasisSpec {
                        radial_reparam: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                        length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                        power: 1.0,
                        nullspace_order: DuchonNullspaceOrder::Linear,
                        identifiability: SpatialIdentifiability::default(),
                        aniso_log_scales: None,
                        operator_penalties: DuchonOperatorPenaltySpec::default(),
                        boundary: OneDimensionalBoundary::Open,
                        periodic: None,
                    },
                    input_scale: None,
                },
                shape: gam::smooth::ShapeConstraint::None.into(),
            },
            SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "pc2".to_string(),
                basis: SmoothBasisSpec::Duchon {
                    feature_cols: vec![1],
                    spec: DuchonBasisSpec {
                        radial_reparam: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                        length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                        power: 1.0,
                        nullspace_order: DuchonNullspaceOrder::Linear,
                        identifiability: SpatialIdentifiability::default(),
                        aniso_log_scales: None,
                        operator_penalties: DuchonOperatorPenaltySpec::default(),
                        boundary: OneDimensionalBoundary::Open,
                        periodic: None,
                    },
                    input_scale: None,
                },
                shape: gam::smooth::ShapeConstraint::None.into(),
            },
            SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "pc3".to_string(),
                basis: SmoothBasisSpec::Duchon {
                    feature_cols: vec![2],
                    spec: DuchonBasisSpec {
                        radial_reparam: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                        length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                        power: 1.0,
                        nullspace_order: DuchonNullspaceOrder::Linear,
                        identifiability: SpatialIdentifiability::default(),
                        aniso_log_scales: None,
                        operator_penalties: DuchonOperatorPenaltySpec::default(),
                        boundary: OneDimensionalBoundary::Open,
                        periodic: None,
                    },
                    input_scale: None,
                },
                shape: gam::smooth::ShapeConstraint::None.into(),
            },
        ],
        level: Default::default(),
    };
    let headers = vec!["pc1".to_string(), "pc2".to_string(), "pc3".to_string()];

    let warnings = collect_smooth_structure_warnings(&spec, &headers, "model");

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("3 separate 1D duchon spatial smooths"));
    assert!(warnings[0].contains("[pc1, pc2, pc3]"));
    assert!(warnings[0].contains("TIP:"));
    assert!(
        warnings[0].contains("s(pc1, bs=duchon) + s(pc2, bs=duchon) + s(pc3, bs=duchon)")
    );
    assert!(warnings[0].contains("duchon(pc1, pc2, pc3)"));
}

#[test]
fn does_notwarn_for_singlemultivariate_matern_spatial_term() {
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1, 2],
                spec: MaternBasisSpec {
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    length_scale: gam::terms::basis::MaternLengthScale::fixed(1.0),
                    nu: MaternNu::ThreeHalves,
                    include_intercept: false,
                    identifiability: gam::basis::MaternIdentifiability::default(),
                    aniso_log_scales: None,
                    periodic: None,
                },
                input_scale: None,
            },
            shape: gam::smooth::ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let headers = vec!["pc1".to_string(), "pc2".to_string(), "pc3".to_string()];

    let warnings = collect_smooth_structure_warnings(&spec, &headers, "model");

    assert!(warnings.is_empty());
}

#[test]
fn warns_for_linear_terms_overlappingwith_smoothvariables() {
    let spec = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "pc1".to_string(),
            feature_cols: vec![0],
            double_penalty: true,
            coefficient_geometry: LinearCoefficientGeometry::default(),
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon(pc1, pc2, pc3)".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0, 1, 2],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec::default(),
                    boundary: OneDimensionalBoundary::Open,
                    periodic: None,
                },
                input_scale: None,
            },
            shape: gam::smooth::ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let headers = vec!["pc1".to_string(), "pc2".to_string(), "pc3".to_string()];

    let warnings = collect_smooth_structure_warnings(&spec, &headers, "model");

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("`duchon(pc1, pc2, pc3)` leaves `pc1` to the linear terms"));

    // `pc1:x` is no function of the smooth's variables, so nothing is shared.
    let mut interaction = spec;
    interaction.linear_terms[0].feature_cols = vec![0, 3];
    assert!(collect_smooth_structure_warnings(&interaction, &headers, "model").is_empty());
}

#[test]
fn warns_for_nested_smooth_terms_with_hierarchical_ownership() {
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![
            SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "duchon(pc1, pc2)".to_string(),
                basis: SmoothBasisSpec::Duchon {
                    feature_cols: vec![0, 1],
                    spec: DuchonBasisSpec {
                        radial_reparam: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                        length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                        power: 1.0,
                        nullspace_order: DuchonNullspaceOrder::Linear,
                        identifiability: SpatialIdentifiability::default(),
                        aniso_log_scales: None,
                        operator_penalties: DuchonOperatorPenaltySpec::default(),
                        boundary: OneDimensionalBoundary::Open,
                        periodic: None,
                    },
                    input_scale: None,
                },
                shape: gam::smooth::ShapeConstraint::None.into(),
            },
            SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "s(pc1)".to_string(),
                basis: SmoothBasisSpec::BSpline1D {
                    feature_col: 0,
                    spec: BSplineBasisSpec {
                        degree: 3,
                        penalty_order: 2,
                        knotspec: BSplineKnotSpec::Generate {
                            data_range: (0.0, 1.0),
                            num_internal_knots: 4,
                        },
                        double_penalty: false,
                        identifiability: BSplineIdentifiability::default(),
                        boundary: OneDimensionalBoundary::Open,
                        boundary_conditions: BSplineBoundaryConditions::default(),
                    },
                },
                shape: gam::smooth::ShapeConstraint::None.into(),
            },
        ],
        level: Default::default(),
    };
    let headers = vec!["pc1".to_string(), "pc2".to_string()];

    let warnings = collect_smooth_structure_warnings(&spec, &headers, "model");

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("duchon(pc1, pc2)"));
    assert!(warnings[0].contains("s(pc1)"));
    assert!(warnings[0].contains("automatic hierarchical ownership"));
    assert!(warnings[0].contains("residualized against that overlap"));
}

#[test]
fn prediction_csv_leads_with_the_id_column() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("predictions.csv");
    let ids = |name: &str| IdColumn {
        name: name.to_string(),
        values: vec!["p1".to_string(), "p2".to_string()],
    };
    let columns = [("eta", vec![0.5, -0.25]), ("mean", vec![0.62, 0.44])];
    write_prediction_csv(&path, Some(&ids("person_id")), &columns).expect("write predictions");
    assert_eq!(
        fs::read_to_string(&path).expect("read predictions"),
        "person_id,eta,mean\np1,0.5,0.62\np2,-0.25,0.44\n"
    );
    let refused = write_prediction_csv(&path, Some(&ids("mean")), &columns)
        .expect_err("an id column may not shadow a prediction");
    assert!(refused.to_string().contains("already contains id column 'mean'"), "{refused}");
}

#[test]
fn prediction_id_column_echoes_the_written_ids() {
    // Every cell here parses as a number, so the numeric loader typed the
    // column Continuous and printed `00123` as `123`, the int64 key 2^53+1 as
    // 2^53, and refused `NA`. The IDs must come back exactly as written.
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("ids.csv");
    fs::write(&path, "id,x\n00123,0.5\n9007199254740993,1.5\nNA,2.0\n1.10,2.5\n")
        .expect("write id csv");
    let ids = IdColumn::read(&path, Some("id"), 4)
        .expect("load id column")
        .expect("an id column was named");
    assert_eq!(ids.values, ["00123", "9007199254740993", "NA", "1.10"]);
    let err = IdColumn::read(&path, Some("id"), 3)
        .err()
        .expect("an id column whose length differs from the predictions is refused");
    assert!(err.contains("row count 4"), "unexpected error: {err}");
}

/// A fit weighted by `w` on `rows` rows of `x`, `z` and `y`, whose noise has standard deviation
/// `0.3/√w`, and the table it was fit on.
fn weighted_fit(formula: &str, rows: usize) -> (SavedModel, Dataset) {
    let mut rng = StdRng::seed_from_u64(3560);
    let mut csv = String::from("x,z,y,w\n");
    for i in 0..rows {
        let x = i as f64 / rows as f64;
        let z = (7.0 * i as f64 / rows as f64).fract();
        let w = if i % 2 == 0 { 1.0 } else { 100.0 };
        let noise: f64 = StandardNormal.sample(&mut rng);
        let y = 1.0 + x + (6.0 * x).sin() + 0.3 * noise / f64::sqrt(w);
        csv.push_str(&format!("{x},{z},{y},{w}\n"));
    }
    let work = Workspace::new(&csv);
    let model = work.fit(formula, &["--weights-column", "w"]).expect("weighted Gaussian fit");
    let extras = ["y", "w"].map(str::to_string);
    let data =
        load_datasetwith_model_schema_extra(std::path::Path::new(&work.path("train.csv")), &model, &extras)
            .expect("load the table");
    (model, data)
}

/// Prediction runs in row chunks. A row's columns are the same wherever it stands in the table, its
/// own weight included.
#[test]
fn a_predicted_row_does_not_depend_on_its_chunk() {
    let (model, small) = weighted_fit("y ~ x + s(z)", 120);
    let width = model.fit_result.as_ref().expect("fit").beta.len();
    let rows = gam_runtime::resource::rows_for_target_bytes(
        gam::ResourcePolicy::default_library().row_chunk_target_bytes,
        width,
    ) + 77;
    let mut tiled = small.clone();
    tiled.values = ndarray::Array2::from_shape_fn((rows, small.values.ncols()), |(row, column)| {
        small.values[[row % small.values.nrows(), column]]
    });
    let options = gam_predict::PredictOptions {
        level: Some(0.9),
        observation_interval: true,
        ..Default::default()
    };
    let expected = gam_predict::predict_table(&model, &small, &options).expect("small table");
    let found = gam_predict::predict_table(&model, &tiled, &options).expect("chunked table");
    let names: Vec<&str> = found.columns.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "linear_predictor_plugin",
            "mean_plugin",
            "posterior_mean",
            "linear_predictor_standard_error",
            "posterior_mean_standard_error",
            "posterior_mean_lower",
            "posterior_mean_upper",
            "observation_lower",
            "observation_upper",
        ]
    );
    assert_eq!(found.uncertainty_covariance, expected.uncertainty_covariance);
    for ((name, values), (_, reference)) in found.columns.iter().zip(&expected.columns) {
        assert_eq!(values.len(), rows, "{name}");
        for (row, value) in values.iter().enumerate() {
            let wanted = reference[row % reference.len()];
            assert!(
                (value - wanted).abs() <= 1e-10 * wanted.abs().max(1.0),
                "{name}[{row}] is {value}, and {wanted} in the small table"
            );
        }
    }
}

/// A split-conformal band lies around the published point, scaled by each row's own weight.
#[test]
fn a_split_conformal_band_prices_each_rows_weight() {
    let (model, table) = weighted_fit("y ~ x + s(z)", 400);
    let options = gam_predict::PredictOptions {
        level: Some(0.9),
        ..Default::default()
    };
    let band = gam_predict::conformal_routes::split_conformal_prediction(
        &model, &table, &table, &options,
    )
    .expect("split-conformal band");
    let point = gam_predict::predict_table(&model, &table, &options).expect("point");
    let column = |name: &str| band.column(name).expect("a published column").to_vec();
    assert_eq!(point.column("posterior_mean"), band.column("posterior_mean"));
    let (mean, lower, upper) = (
        column("posterior_mean"),
        column("posterior_mean_lower"),
        column("posterior_mean_upper"),
    );
    // Neighbours differ in weight by 100 and hardly in the standard error of the mean.
    for row in (0..400).step_by(2) {
        let [light, heavy] = [row, row + 1].map(|row| upper[row] - lower[row]);
        assert!(light > 3.0 * heavy, "row {row}: {light} against {heavy}");
        assert!((upper[row] + lower[row] - 2.0 * mean[row]).abs() < 1e-9);
    }
    let y = table.values.column(table.column_map()["y"]);
    let covered = (0..400)
        .filter(|&row| lower[row] <= y[row] && y[row] <= upper[row])
        .count();
    assert!(covered >= 360, "{covered} of the 400 calibration rows are covered");
}

#[test]
fn gaussian_location_scale_generate_restores_sigma_to_response_units() {
    // The persisted log-σ coefficient is already in RAW response units:
    // `rescale_gaussian_location_scale_to_raw` shifts that intercept by
    // `+ln(response_scale)` at fit time, so `exp(η_ls)` carries one factor of
    // the scale on its own. The soft floor sits OUTSIDE the exp and cannot ride
    // that shift, so it is the only piece still standardized and the only piece
    // multiplied here:
    //
    //   σ_raw = response_scale·sigma_floor + exp(η_ls)
    //         = response_scale·(sigma_floor + exp(η_internal))
    //
    // Scaling the whole `(floor + exp(η_ls))` instead would apply
    // `response_scale` twice on the exp term and break σ's response-scale
    // equivariance -- the defect behind #1874/#1928, and precisely what this
    // fixture used to assert.
    //
    // Pick the input so σ exits at 2.0 exactly under the real convention:
    // exp(η_ls) = 2.0 − 8·INTERCEPT_ONLY_GAUSSIAN_SIGMA_FLOOR = 1.92.
    let model = intercept_only_gaussian_location_scale_model(-3.0, (1.92f64).ln(), 8.0);
    let spec = generative_spec_for_saved_model(&model, &rows_without_columns(2))
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "generate gaussian location-scale", e));
    assert_eq!(spec.mean.to_vec(), vec![-3.0, -3.0]);
    match spec.noise {
        gam::generative::NoiseModel::Gaussian { sigma } => {
            assert!(sigma.iter().all(|&v| (v - 2.0).abs() < 1e-12));
        }
        _ => panic!("expected Gaussian noise model"),
    }
}

/// `gam generate` on a weighted Gaussian fit draws a row with the variance over its weight, which
/// it reads from the new data.
#[test]
fn generate_reads_the_weight_column_of_a_weighted_fit() {
    let mut table = String::from("x,y,w\n");
    for i in 0..60 {
        let x = i as f64 / 60.0;
        let wobble = [0.3, -0.5, 0.2, 0.4, -0.4][i % 5];
        let w = if i % 2 == 0 { 1.0 } else { 100.0 };
        table.push_str(&format!("{x},{},{w}\n", 1.0 + x + wobble / f64::sqrt(w)));
    }
    let work = Workspace::new(&table);
    work.fit("y ~ x", &["--weights-column", "w"]).expect("weighted Gaussian fit");
    let [train, model, out] = ["train.csv", "model.json", "draws.csv"].map(|name| work.path(name));
    run_cli(&["generate", &model, &train, "--n-draws", "400", "--seed", "7", "--out", &out])
        .expect("draws for a table with its weight column");
    let (rows, values) = (csv_column(&out, "row"), csv_column(&out, "value"));
    let [light, heavy] = [0.0, 1.0].map(|row| {
        let drawn: Vec<f64> =
            rows.iter().zip(&values).filter(|(r, _)| **r == row).map(|(_, value)| *value).collect();
        assert_eq!(drawn.len(), 400);
        let mean = drawn.iter().sum::<f64>() / 400.0;
        (drawn.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 400.0).sqrt()
    });
    // Each standard deviation has a relative standard error of `1/√(2·400)`.
    assert!(
        (light / heavy / 10.0 - 1.0).abs() < 0.2,
        "a weight of 100 divides the standard deviation by 10: {light} against {heavy}"
    );
}

/// gam#3316: `gam predict` on a survival marginal-slope model publishes the
/// library's `predict_survival` posterior mean, not a probit-normal integral of
/// a delta-method Gaussian for eta. The CLI columns must be the library's
/// surfaces at each row's own exit time, band included.
#[test]
fn cli_survival_marginal_slope_predict_publishes_library_posterior_mean_3316() {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, InferenceCovarianceMode,
        predict_survival_with_band,
    };
    let n = 80usize;
    let mut csv = String::from("t0,t1,event,x,z\n");
    let mut state: u64 = 0x3316;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    for i in 0..n {
        let x = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
        let z = gam::probability::standard_normal_quantile(uniform())
            .expect("normal quantile");
        // Probit survival S(t) = Phi(-(log t - 0.4 x - 0.5 z)): draw t from it.
        let e = gam::probability::standard_normal_quantile(uniform())
            .expect("normal quantile");
        let t = (0.4 * x + 0.5 * z + e).exp();
        let censor = (1.5 * uniform()).exp();
        let (time, event) = if t <= censor { (t, 1) } else { (censor, 0) };
        csv.push_str(&format!("0,{time},{event},{x},{z}\n"));
    }
    let work = Workspace::new(&csv);
    let slope = ["--slope-formula", "1", "--z-column", "z"];
    let likelihood = ["--survival-likelihood", "marginal-slope"];
    let model = work
        .fit("Surv(t0, t1, event) ~ x", &[&slope[..], &likelihood].concat())
        .expect("survival marginal-slope fit");
    let band = ["--uncertainty", "--level", "0.9", "--covariance-mode", "conditional"];
    let pred_path = work.predict("train.csv", &band).expect("survival marginal-slope predict");
    let dataset = load_dataset_projected(
        std::path::Path::new(&work.path("train.csv")),
        &["t0", "t1", "event", "x", "z"].map(String::from),
    )
    .expect("load survival dataset");
    let col_map = dataset.column_map();
    let zeros = Array1::<f64>::zeros(n);
    // The library prediction the CLI's `--uncertainty` publishes: the posterior
    // mean with the central band of its law at the requested level (gam#3560).
    let library = predict_survival_with_band(
        SurvivalPredictRequest {
            model: &model,
            data: dataset.values.view(),
            col_map: &col_map,
            training_headers: model.payload().training_headers.as_ref(),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: None,
            with_uncertainty: true,
            estimand: SurvivalPredictEstimand::PosteriorMean,
        },
        InferenceCovarianceMode::Conditional,
        0.9,
    )
    .expect("library survival predict");
    let plugin = library
        .survival_plugin
        .as_ref()
        .expect("the posterior-mean prediction keeps its plug-in by name");
    let survival_se = library
        .survival_se
        .as_ref()
        .expect("uncertainty was requested");
    let eta_se = library.eta_se.as_ref().expect("uncertainty was requested");
    let survival_lower = library
        .survival_lower
        .as_ref()
        .expect("a band was requested");
    let survival_upper = library
        .survival_upper
        .as_ref()
        .expect("a band was requested");
    // The CSV writes every value as its shortest round-trip decimal, so a
    // published cell parses back to the library value exactly.
    let assert_published = |column: &str, row: usize, expected: f64| {
        let published = csv_value_at(&pred_path, row, column);
        assert_eq!(
            published.to_bits(),
            expected.to_bits(),
            "row {row} `{column}`: CSV published {published:e}, library {expected:e}"
        );
    };
    let mut max_gap_to_delta = 0.0f64;
    for i in 0..n {
        let mean = library.survival[[i, 0]];
        let sd = survival_se[[i, 0]];
        assert_published("survival_prob", i, mean);
        assert_published("survival_prob_plugin", i, plugin[[i, 0]]);
        assert_published("eta", i, library.linear_predictor[i]);
        assert_published("eta_std_error", i, eta_se[i]);
        assert_published("std_error", i, sd);
        assert_published("mean_lower", i, survival_lower[[i, 0]]);
        assert_published("mean_upper", i, survival_upper[[i, 0]]);
        let delta = normal_cdf(-library.linear_predictor[i] / (1.0 + eta_se[i] * eta_se[i]).sqrt());
        max_gap_to_delta = max_gap_to_delta.max((mean - delta).abs());
    }
    eprintln!(
        "[gam#3316] max |library posterior mean - delta-method Phi(-eta/sqrt(1+se^2))| = {max_gap_to_delta:.3e}"
    );
}

fn rows_without_columns(rows: usize) -> gam_data::EncodedDataset {
    gam_data::EncodedDataset {
        headers: vec![],
        values: Array2::zeros((rows, 0)),
        schema: DataSchema { columns: vec![] },
        column_kinds: vec![],
    }
}

/// Two rows of `entry` and `exit` times.
fn entry_exit_table() -> gam_data::EncodedDataset {
    let column = |name: &str| SchemaColumn {
        name: name.to_string(),
        kind: ColumnKindTag::Continuous,
        levels: vec![],
    };
    gam_data::EncodedDataset {
        headers: vec!["entry".to_string(), "exit".to_string()],
        values: array![[10.0, 20.0], [12.0, 24.0]],
        schema: DataSchema {
            columns: vec![column("entry"), column("exit")],
        },
        column_kinds: vec![ColumnKindTag::Continuous; 2],
    }
}

#[test]
fn predict_table_supports_saved_latent_window_models() {
    let table = entry_exit_table();
    let data = &table.values;
    let age_entry = data.column(0).to_owned();
    let age_exit = data.column(1).to_owned();
    let time_cfg = gam::families::survival::construction::SurvivalTimeBasisConfig::ISpline {
        degree: 2,
        knots: Array1::zeros(0),
        keep_cols: Vec::new(),
    };
    let time_build = gam::families::survival::construction::build_survival_time_basis(
        &age_entry,
        &age_exit,
        time_cfg,
        Some(2),
    )
    .expect("build latent survival test time basis");
    let p_time = time_build.x_exit_time.ncols();
    let time_anchor =
        gam::families::survival::construction::survival_earliest_entry_time_anchor(&age_entry)
            .expect("resolve latent survival test time anchor");
    let blocks = vec![
        gam::estimate::FittedBlock {
            beta: Array1::zeros(p_time),
            role: BlockRole::Time,
            edf: p_time as f64,
            lambdas: Array1::zeros(0),
        },
        gam::estimate::FittedBlock {
            beta: array![0.0],
            role: BlockRole::Mean,
            edf: 1.0,
            lambdas: Array1::zeros(0),
        },
    ];
    let fit_result = compact_saved_multiblock_fit_result(
        blocks,
        Array1::zeros(0),
        1.0,
        Some(Array2::<f64>::eye(p_time + 1)),
        None,
        None,
        saved_fit_summary_fixture(),
    ).expect("saved fit reconstruction");
    let mut payload = test_payload(
        "Surv(entry, exit, event) ~ 1",
        FittedFamily::LatentSurvival {
            frailty: gam::families::survival::lognormal_kernel::FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Fixed { sigma: 0.3 },
                loading: gam::families::survival::lognormal_kernel::HazardLoading::Full,
            },
        },
        "latent-survival",
    );
    payload.fit_result = Some(fit_result);
    payload.survival_entry = Some("entry".to_string());
    payload.survival_exit = Some("exit".to_string());
    payload.survival_event = Some("event".to_string());
    payload.survivalspec = Some("net".to_string());
    payload.survival_baseline_target = Some("weibull".to_string());
    payload.survival_baseline_scale = Some(15.0);
    payload.survival_baseline_shape = Some(1.3);
    payload.survival_time_basis = Some("ispline".to_string());
    payload.survival_time_degree = time_build.degree;
    payload.survival_time_knots = time_build.knots.clone();
    payload.survival_time_keep_cols = time_build.keep_cols.clone();
    payload.survival_time_anchor = Some(time_anchor);
    payload.set_training_feature_metadata(
        vec!["entry".to_string(), "exit".to_string()],
        vec![(0.0, 0.0); 2],
    );
    payload.resolved_termspec = Some(empty_termspec());
    let model = SavedModel::from_payload(payload);

    let spec = generative_spec_for_saved_model(&model, &table)
        .expect("saved latent survival model should expose its exact event-window law");
    assert!(
        spec.mean
            .iter()
            .all(|probability| { probability.is_finite() && (0.0..=1.0).contains(probability) })
    );
    let draws = sampleobservation_seeded_replicates(&spec, 0, 31, 2300)
        .expect("sample saved latent survival event-window law");
    assert_eq!(draws.shape(), [31, data.nrows()]);
    assert!(draws.iter().all(|value| *value == 0.0 || *value == 1.0));

    let mut binary_payload = model.payload().clone();
    binary_payload.family_state = FittedFamily::LatentBinary {
        frailty: gam::families::survival::lognormal_kernel::FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.3 },
            loading: gam::families::survival::lognormal_kernel::HazardLoading::Full,
        },
    };
    binary_payload.family = "latent-binary".to_string();
    let binary_model = SavedModel::from_payload(binary_payload);
    let binary_spec = generative_spec_for_saved_model(&binary_model, &table)
        .expect("saved latent-binary model should expose its exact event-window law");
    assert_eq!(spec.mean, binary_spec.mean);

    let options = PredictOptions {
        level: Some(0.95),
        ..PredictOptions::default()
    };
    let window = predict_table(&model, &table, &options).expect("the window's posterior law");
    let names: Vec<&str> = window.columns.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names.join(","),
        "eta,survival_prob_plugin,survival_prob,failure_prob,std_error,mean_lower,mean_upper"
    );
    let event = predict_table(&binary_model, &table, &options).expect("the event's posterior law");
    let names: Vec<&str> = event.columns.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names.join(","),
        "linear_predictor,mean_plugin,mean,std_error,mean_lower,mean_upper"
    );
    for row in 0..data.nrows() {
        let survival = |name: &str| window.column(name).expect("a survival column")[row];
        let response = |name: &str| event.column(name).expect("an event column")[row];
        assert!((survival("survival_prob_plugin") - (1.0 - spec.mean[row])).abs() < 1e-12);
        assert!(survival("std_error") > 0.0);
        assert!(
            0.0 <= survival("mean_lower")
                && survival("mean_lower") < survival("survival_prob")
                && survival("survival_prob") < survival("mean_upper")
                && survival("mean_upper") <= 1.0
        );
        assert_eq!(response("mean"), survival("failure_prob"));
        assert_eq!(response("std_error"), survival("std_error"));
        assert_eq!(response("mean_lower"), 1.0 - survival("mean_upper"));
        assert_eq!(response("mean_upper"), 1.0 - survival("mean_lower"));
    }
}

#[test]
fn evaluate_survival_baseline_matches_gompertz_makeham_formula() {
    let cfg = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::GompertzMakeham,
        scale: None,
        shape: Some(0.07),
        rate: Some(0.012),
        makeham: Some(0.003),
    };
    let age = 11.5;
    let (eta, derivative) = evaluate_survival_baseline(age, &cfg)
        .expect("evaluate gompertz-makeham baseline");
    let shape = cfg.shape.expect("shape");
    let rate = cfg.rate.expect("rate");
    let makeham = cfg
        .makeham
        .expect("makeham");
    let cumulative_hazard = makeham * age + (rate / shape) * ((shape * age).exp() - 1.0);
    let expected_eta = cumulative_hazard.ln();
    let expected_derivative = (makeham + rate * (shape * age).exp()) / cumulative_hazard;
    assert!((eta - expected_eta).abs() <= 1e-12);
    assert!((derivative - expected_derivative).abs() <= 1e-12);
}

#[test]
fn evaluate_survival_baseline_handles_nearzero_gompertz_makeham_shape() {
    let cfg = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::GompertzMakeham,
        scale: None,
        shape: Some(1e-14),
        rate: Some(0.012),
        makeham: Some(0.003),
    };
    let age = 11.5;
    let (eta, derivative) = evaluate_survival_baseline(age, &cfg)
        .expect("evaluate near-zero gompertz-makeham");
    let cumulative_hazard = (cfg.rate.expect("rate")
        + cfg.makeham.expect("makeham"))
        * age;
    let expected_eta = cumulative_hazard.ln();
    let expected_derivative = 1.0 / age;
    assert!((eta - expected_eta).abs() <= 1e-12);
    assert!((derivative - expected_derivative).abs() <= 1e-12);
}

fn parse_survival_inverse_link(
    link: &str,
    mixture_rho: Option<&str>,
    sas_init: Option<&str>,
    beta_logistic_init: Option<&str>,
) -> Result<InverseLink, String> {
    parse_config_survival_inverse_link(SurvivalInverseLinkInput {
        link: Some(link),
        mixture_rho,
        sas_init,
        beta_logistic_init,
        survival_distribution: "gaussian",
    })
}

#[test]
fn structural_survival_fit_is_time_unit_invariant() {
    let fit_structural_survival_eta = |age_entry: &Array1<f64>,
                                       age_exit: &Array1<f64>,
                                       event_target: &Array1<u8>,
                                       knots| {
        let time_build = build_survival_time_basis(
            age_entry,
            age_exit,
            SurvivalTimeBasisConfig::ISpline {
                degree: 2,
                knots,
                keep_cols: Vec::new(),
            },
            None,
        )
        .expect("build structural survival time basis");
        let p_time = time_build.x_exit_time.ncols();
        let penalties = gam::families::survival::PenaltyBlocks::new(
            time_build
                .penalties
                .iter()
                .enumerate()
                .filter(|(_, s)| s.nrows() == p_time && s.ncols() == p_time)
                .map(|(idx, s)| gam::families::survival::PenaltyBlock {
                    matrix: s.clone(),
                    lambda: 5e-1,
                    range: 0..p_time,
                    nullspace_dim: time_build.nullspace_dims.get(idx).copied().unwrap_or(0),
                })
                .collect(),
        );
        let weights = Array1::ones(age_entry.len());
        let no_offset = Array1::zeros(age_entry.len());
        let mut model = gam::families::survival::WorkingModelSurvival::from_time_and_covariates(
            gam::families::survival::SurvivalTimeCovarInputs {
                age_entry: age_entry.view(),
                age_exit: age_exit.view(),
                event_target: event_target.view(),
                sampleweight: weights.view(),
                time_entry: time_build.x_entry_time.to_dense(),
                time_exit: time_build.x_exit_time.to_dense(),
                time_derivative: time_build.x_derivative_time.to_dense(),
                covariates: Arc::new(Array2::zeros((age_entry.len(), 0))),
            },
            gam::families::survival::SurvivalBaselineOffsets {
                eta_entry: no_offset.view(),
                eta_exit: no_offset.view(),
                derivative_exit: no_offset.view(),
            },
            penalties,
        )
        .expect("construct structural survival model");
        model
            .set_structural_monotonicity(p_time)
            .expect("enable structural monotonicity");
        let mut beta0 = Array1::<f64>::zeros(p_time);
        beta0.fill(0.1);
        let mut constrained_model = model;
        let lb = Array1::from_elem(p_time, 0.0_f64);
        let summary = gam::pirls::runworking_model_pirls(
            &mut constrained_model,
            gam::types::Coefficients::new(beta0),
            &gam::pirls::WorkingModelPirlsOptions {
                max_iterations: 400,
                convergence_tolerance: 1e-6,
                max_step_halving: 40,
                firth_bias_reduction: false,
                coefficient_lower_bounds: Some(lb),
                linear_constraints: None,
                initial_lm_lambda: None,
            },
            None,
        )
        .expect("fit structural survival model");
        assert!(
            matches!(
                summary.status,
                gam::pirls::PirlsStatus::Converged | gam::pirls::PirlsStatus::StalledAtValidMinimum
            ),
            "unexpected PIRLS status: {:?} after {} iterations, grad_norm={:.3e}",
            summary.status,
            summary.iterations,
            summary.lastgradient_norm
        );
        let beta = summary.beta.as_ref().to_owned();
        let eta = time_build.x_exit_time.dot(&beta);
        let surv = eta.mapv(|v| (-v.exp()).exp().clamp(0.0, 1.0));
        let state = constrained_model.update_state(&beta).expect("evaluate fitted structural survival state");
        (eta, surv, state.deviance)
    };

    let age_entry_days = Array1::from_vec(vec![10.0, 20.0, 40.0, 80.0, 120.0, 160.0]);
    let age_exit_days = Array1::from_vec(vec![15.0, 35.0, 60.0, 100.0, 150.0, 220.0]);
    let event_target = Array1::from_vec(vec![1u8, 0u8, 1u8, 0u8, 1u8, 1u8]);
    let knots_days = Array1::from_vec(vec![2.0, 2.0, 2.0, 2.0, 4.0, 5.5, 5.5, 5.5, 5.5]);

    let (eta_days, surv_days, deviance_days) = fit_structural_survival_eta(
        &age_entry_days,
        &age_exit_days,
        &event_target,
        knots_days.clone(),
    );

    let time_scale = 365.25;
    let age_entry_years = age_entry_days.mapv(|v| v / time_scale);
    let age_exit_years = age_exit_days.mapv(|v| v / time_scale);
    let knots_years = knots_days.mapv(|v| v - time_scale.ln());
    let (eta_years, surv_years, deviance_years) = fit_structural_survival_eta(
        &age_entry_years,
        &age_exit_years,
        &event_target,
        knots_years,
    );

    assert_eq!(eta_days.len(), eta_years.len());
    assert_eq!(surv_days.len(), surv_years.len());
    for i in 0..eta_days.len() {
        assert!(
            (eta_days[i] - eta_years[i]).abs() <= 1e-5,
            "fitted eta mismatch at row {i}: days={} years={}",
            eta_days[i],
            eta_years[i]
        );
        assert!(
            (surv_days[i] - surv_years[i]).abs() <= 1e-6,
            "fitted survival mismatch at row {i}: days={} years={}",
            surv_days[i],
            surv_years[i]
        );
    }

    let event_count = event_target.iter().map(|d| f64::from(*d)).sum::<f64>();
    let expected_deviance_shift = -2.0 * event_count * time_scale.ln();
    assert!(
        (deviance_years - deviance_days - expected_deviance_shift).abs() <= 1e-5,
        "fitted deviance shift mismatch: years={} days={} expected_shift={expected_deviance_shift}",
        deviance_years,
        deviance_days
    );
}

/// A six-row, intercept-only survival table must converge through `gam fit`: the
/// I-spline time basis, the smoothing search and the constrained solver on an
/// underdetermined problem.
#[test]
fn survival_integration_small_dataset_converges() {
    Workspace::new(SURVIVAL_CSV)
        .fit_request(
            "Surv(entry, exit, event) ~ 1",
            r#"{"survival_likelihood":"transformation","time_degree":2,"time_num_internal_knots":4}"#,
        )
        .expect("survival fit on six rows");
}

#[test]
fn a_transformation_fit_request_with_timewiggle_is_refused() {
    let work = Workspace::new(SURVIVAL_CSV);
    let err = work
        .fit_request(
            "Surv(entry, exit, event) ~ timewiggle(degree=3, internal_knots=4)",
            r#"{"survival_likelihood":"transformation","baseline_target":"gompertz-makeham"}"#,
        )
        .map(|_| ())
        .expect_err("the transformation fit has no time wiggle");
    assert!(
        err.contains("timewiggle(...) is not defined for survival_likelihood='transformation'"),
        "{err}"
    );
    assert!(!std::path::Path::new(&work.path("model.json")).exists(), "a refused fit left a model");
}

#[test]
fn survival_location_scale_rejects_linkwiggle_for_mixture_inverse_link() {
    let err = Workspace::new(SURVIVAL_CSV)
        .fit_request(
            "Surv(entry, exit, event) ~ 1 + linkwiggle(degree=2, internal_knots=2)",
            r#"{"survival_likelihood":"location-scale","link":"loglog",
                "time_degree":2,"time_num_internal_knots":4}"#,
        )
        .map(|_| ())
        .expect_err("mixture-backed survival linkwiggle should be rejected before fitting");
    assert!(
        err.contains("does not support latent-cloglog, SAS, BetaLogistic, or Mixture links"),
        "unexpected error: {err}",
    );
}

#[test]
fn survival_time_basis_rejects_reversed_intervals_before_basis_construction() {
    let age_entry = Array1::from_vec(vec![1.0, 3.0]);
    let age_exit = Array1::from_vec(vec![2.0, 2.5]);
    let err = match build_survival_time_basis(
        &age_entry,
        &age_exit,
        SurvivalTimeBasisConfig::ISpline {
            degree: 3,
            knots: Array1::zeros(0),
            keep_cols: Vec::new(),
        },
        Some(4),
    ) {
        Ok(_) => panic!("exit before entry should fail"),
        Err(err) => err,
    };

    assert!(err.contains("survival time basis requires exit times >= entry times (row 2)"));
}

#[test]
fn saved_linkwiggle_derivative_matches_exact_constrained_basis_chain_rule() {
    let q0 = array![-1.25, -0.2, 0.35, 1.4];
    let knots = vec![-2.0, -2.0, -2.0, -2.0, -0.5, 0.5, 2.0, 2.0, 2.0, 2.0];
    let knot_arr = Array1::from_vec(knots.clone());
    let constrained_cols = monotone_wiggle_basis_with_derivative_order(q0.view(), &knot_arr, 3, 0)
        .expect("build monotone link-wiggle basis")
        .ncols();
    let beta_link_wiggle = (0..constrained_cols)
        .map(|j| match j % 5 {
            0 => 0.2,
            1 => 0.15,
            2 => 0.05,
            3 => 0.1,
            _ => 0.08,
        })
        .collect::<Vec<_>>();
    // The wiggle coefficients are read from the fit's LinkWiggle block, the
    // only saved coefficient store (#4507).
    let model = intercept_only_binomial_location_scale_model(
        0.0,
        0.0,
        Array2::<f64>::eye(2 + constrained_cols),
        Some(beta_link_wiggle.clone()),
        Some(knots),
        Some(3),
    );

    let exact = test_saved_linkwiggle_derivative_q0(&q0, &model)
        .expect("exact derivative");
    let constrained_deriv = test_saved_linkwiggle_design(&q0, &model)
        .expect("design path should succeed")
        .expect("wiggle design")
        .ncols();
    assert_eq!(constrained_deriv, beta_link_wiggle.len());

    let d_basis = test_saved_linkwiggle_basis(&q0, &model, BasisOptions::first_derivative())
        .expect("derivative basis")
        .expect("wiggle derivative basis");
    let expected = d_basis.dot(&Array1::from_vec(beta_link_wiggle)) + 1.0;
    for i in 0..q0.len() {
        assert!(
            (exact[i] - expected[i]).abs() <= 1e-12,
            "wiggle dq/dq0 mismatch at row {i}: got {}, expected {}",
            exact[i],
            expected[i]
        );
    }
}

#[test]
fn auxiliary_formula_rejects_explicit_response_column() {
    let err = parse_matching_auxiliary_formula("noise ~ s(x)", "y", "--predict-noise")
        .expect_err("explicit response should fail");
    assert_eq!(
        err.to_string(),
        "--predict-noise expects only the terms after '~', not a full 'response ~ terms' formula; use --predict-noise 's(x)' instead of --predict-noise 'y ~ s(x)' (or pass '1' for an intercept-only noise model)"
    );
}

#[test]
fn data_schema_rejects_unseen_categorical_levels() {
    let schema = DataSchema {
        columns: vec![SchemaColumn {
            name: "group".to_string(),
            kind: ColumnKindTag::Categorical,
            levels: vec!["ControlGroup".to_string(), "Treatment".to_string()],
        }],
    };
    let headers = vec!["group".to_string()];
    let records = vec![StringRecord::from(vec!["NewGroup"])];
    let err = encode_recordswith_schema(headers, records, &schema, UnseenCategoryPolicy::Error)
        .expect_err("should fail");
    assert!(err.contains("unseen level"));
}

#[test]
fn probit_location_scale_posterior_mean_matches_mc_in_largevariance_correlated_regime() {
    let beta_t = -0.4;
    let beta_ls = -1.3;
    let cov = array![[0.2, 1.5], [1.5, 20.0]];
    let model = intercept_only_binomial_location_scale_model(
        beta_t,
        beta_ls,
        cov.clone(),
        None,
        None,
        None,
    );
    let predicted = posterior_mean_prediction_for_model(&model);
    let mc = mc_nonwiggle_posterior_mean(beta_t, beta_ls, &cov, 120_000, 7);
    assert!(
        (predicted - mc).abs() < 0.03,
        "posterior mean should match Monte Carlo in the hard correlated regime: predicted={predicted}, mc={mc}"
    );
}

#[test]
fn probit_location_scalewiggle_posterior_mean_matches_mc_in_largevariance_regime() {
    let beta_t = -0.4;
    let beta_ls = -1.3;
    let beta_link_wiggle = vec![0.25, 0.10, 0.05, 0.02];
    let cov_diag = vec![0.2, 10.0, 0.4, 0.3, 0.2, 0.1];
    let cov = Array2::from_diag(&Array1::from_vec(cov_diag.clone()));
    let model = intercept_only_binomial_location_scale_model(
        beta_t,
        beta_ls,
        cov,
        Some(beta_link_wiggle.clone()),
        Some(vec![-3.0, -3.0, -3.0, -3.0, 0.0, 3.0, 3.0, 3.0, 3.0]),
        Some(3),
    );
    let predicted = posterior_mean_prediction_for_model(&model);
    let mc = mcwiggle_posterior_mean(
        beta_t,
        beta_ls,
        &beta_link_wiggle,
        &cov_diag,
        &model,
        80_000,
        99,
    );
    assert!(
        (predicted - mc).abs() < 0.03,
        "wiggle posterior mean should match Monte Carlo in the hard regime: predicted={predicted}, mc={mc}"
    );
}

/// gam#2695: a log-logistic AFT truth fitted with a GAUSSIAN location-scale link. The
/// monotone link warp is the only block that can absorb the difference, so the fit must
/// converge and save its warp block.
#[test]
fn a_survival_fit_with_a_wrong_link_bends_it_2695() {
    gam_runtime::test_support::install_diagnostic_logger();
    let mut rows = String::from("entry,exit,event,x\n");
    let n = 240usize;
    for i in 0..n {
        let u = (i as f64 + 0.5) / (n as f64);
        let x = -1.0 + 2.0 * u;
        // log-logistic quantile with scale exp(0.4 x) and shape 1.6
        let t = (u / (1.0 - u)).powf(1.0 / 1.6) * (0.4 * x).exp() * 10.0 + 1.0;
        let event = usize::from(i % 5 != 0);
        rows.push_str(&format!("0,{t:.6},{event},{x:.6}\n"));
    }
    let saved = Workspace::new(&rows)
        .fit_request(
            "Surv(entry, exit, event) ~ 1 + x + linkwiggle(degree=2, internal_knots=3)",
            r#"{"survival_likelihood":"location-scale","time_degree":3,"time_num_internal_knots":6}"#,
        )
        .unwrap_or_else(|e| panic!("survival location-scale fit failed: {e}"));
    let warp_width = saved
        .fit_result
        .as_ref()
        .and_then(|fit| fit.block_by_role(BlockRole::LinkWiggle))
        .map_or(0, |block| block.beta.len());
    assert!(warp_width > 0, "the fit saved no warp coefficients");
}

/// gam#3006: a constant-scale location-scale fit with a link wiggle. The
/// constant scale collapses the time warp to the `−log t` location offset
/// (#892), so the fit is `ReducedParametricAft` and the wiggle composes on
/// `q₀(η_t − log t, η_ls)`. The fit must reach the outer with one ρ per wiggle
/// penalty, save beside the collapsed time axis, load, and predict a survival
/// curve that falls with time.
fn fit_save_predict_survival_location_scale_linkwiggle_3006(location: &str) {
    let mut rng = StdRng::seed_from_u64(3006);
    let mut rows = String::from("entry,exit,event,x\n");
    for _ in 0..400 {
        let x = 2.0 * normal_cdf(StandardNormal.sample(&mut rng)) - 1.0;
        let eps: f64 = StandardNormal.sample(&mut rng);
        let event_time = (1.0 + 0.5 * x + 0.6 * eps).exp();
        let censor_draw: f64 = StandardNormal.sample(&mut rng);
        let censor_time = (1.6 + 0.8 * censor_draw).exp();
        let (exit, event) = if event_time <= censor_time {
            (event_time, 1)
        } else {
            (censor_time, 0)
        };
        rows.push_str(&format!("0,{exit:.6},{event},{x:.6}\n"));
    }
    let work = Workspace::new(&rows);
    let saved = work
        .fit_request(
            &format!("Surv(entry, exit, event) ~ {location} + linkwiggle(internal_knots=4)"),
            r#"{"survival_likelihood":"location-scale"}"#,
        )
        .unwrap_or_else(|e| panic!("`{location}` link-wiggle location-scale fit failed: {e}"));
    let structure = saved
        .survival_location_scale_structure
        .as_ref()
        .expect("location-scale survival fit saves its replay structure");
    assert_eq!(
        structure.time_parameterization,
        SurvivalLocationScaleTimeParameterization::ReducedParametricAft,
        "a constant-scale fit collapses the warp to the -log t location offset",
    );
    let wiggle_width = saved
        .fit_result
        .as_ref()
        .and_then(|fit| fit.block_by_role(BlockRole::LinkWiggle))
        .map_or(0, |block| block.beta.len());
    assert!(wiggle_width > 0, "`{location}` fit saved no link-wiggle coefficients");

    let exits = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
    let mut grid = String::from("entry,exit,event,x\n");
    for exit in exits {
        grid.push_str(&format!("0,{exit},0,0.25\n"));
    }
    work.write("grid.csv", &grid);
    let table = work
        .predict("grid.csv", &[])
        .unwrap_or_else(|e| panic!("`{location}` saved link-wiggle model failed to predict: {e}"));
    let survival = csv_column(&table, "survival_prob");
    assert_eq!(survival.len(), exits.len());
    for (k, pair) in survival.windows(2).enumerate() {
        assert!(
            pair[0].is_finite() && pair[1].is_finite() && pair[1] < pair[0],
            "`{location}`: survival must fall from t={} to t={}: {survival:?}",
            exits[k],
            exits[k + 1],
        );
    }
    assert!(
        survival[0] < 1.0 && survival[exits.len() - 1] > 0.0,
        "`{location}`: survival over the grid must stay inside (0, 1): {survival:?}",
    );
}

#[test]
fn survival_location_scale_linear_location_linkwiggle_saves_and_predicts_3006() {
    fit_save_predict_survival_location_scale_linkwiggle_3006("x");
}

#[test]
fn survival_location_scale_smooth_location_linkwiggle_saves_and_predicts_3006() {
    fit_save_predict_survival_location_scale_linkwiggle_3006("s(x, k=6)");
}

/// Delayed-entry age-scale survival frame (#3037/#3038): six principal components, sex, two study-design covariates and a
/// standardized score `z`, with a Gompertz age hazard observed from a
/// left-truncated entry age.
fn delayed_entry_pc_survival_frame_3037(n: usize, seed: u64) -> String {
    let mut rng = StdRng::seed_from_u64(seed);
    let uniform = |rng: &mut StdRng| normal_cdf(StandardNormal.sample(rng));
    let mut rows = String::from(
        "entry_age,exit_age,event,sex,PC1,PC2,PC3,PC4,PC5,PC6,admin_years,lookback_years,z\n",
    );
    for _ in 0..n {
        let sex = f64::from(u8::from(uniform(&mut rng) < 0.5));
        let pcs: Vec<f64> = (0..6)
            .map(|k| {
                let draw: f64 = StandardNormal.sample(&mut rng);
                draw / (1.0 + k as f64)
            })
            .collect();
        let admin_years = 1.0 + 11.0 * uniform(&mut rng);
        let lookback_years = 10.0 * uniform(&mut rng);
        let z: f64 = StandardNormal.sample(&mut rng);
        let entry = 18.0 + 57.0 * uniform(&mut rng);
        let linear = -8.4 + 0.45 * z + 0.2 * sex + 0.8 * pcs[0] - 0.5 * pcs[1]
            + 0.03 * lookback_years;
        let slope = 0.08;
        let rate = linear.exp();
        let unit_exponential = -(1.0 - uniform(&mut rng)).ln();
        let event_age =
            ((slope * entry).exp() + slope * unit_exponential / rate).ln() / slope;
        let censor_age = entry + admin_years;
        let (exit, event) = if event_age <= censor_age {
            (event_age, 1)
        } else {
            (censor_age, 0)
        };
        rows.push_str(&format!(
            "{entry:.6},{exit:.6},{event},{sex},{},{},{},{},{},{},{admin_years:.6},{lookback_years:.6},{z:.6}\n",
            pcs[0], pcs[1], pcs[2], pcs[3], pcs[4], pcs[5]
        ));
    }
    rows
}

/// gam#3037 / gam#3038: a linear-PC log-scale location-scale fit on a
/// delayed-entry age-scale frame must fit certified and then predict the band
/// rows whose entry sits at a band's lower edge (exit = entry + 3).
#[test]
fn survival_location_scale_linear_pc_log_scale_fits_and_predicts_3037() {
    gam_runtime::test_support::install_diagnostic_logger();
    let work = Workspace::new(&delayed_entry_pc_survival_frame_3037(3828, 3037));
    work.fit_request(
        "Surv(entry_age, exit_age, event) ~ sex + duchon(PC1, PC2, PC3, PC4, PC5, PC6, centers=24) + admin_years + lookback_years + z",
        r#"{"survival_likelihood":"location-scale","noise_formula":"PC1 + PC2 + PC3 + PC4 + PC5 + PC6"}"#,
    )
    .unwrap_or_else(|e| panic!("linear-PC log-scale location-scale fit failed: {e}"));

    let mut bands = String::from(
        "entry_age,exit_age,event,sex,PC1,PC2,PC3,PC4,PC5,PC6,admin_years,lookback_years,z\n",
    );
    for lower in [18.0, 28.0, 38.0, 48.0, 58.0, 68.0] {
        for (k, z) in [-1.5_f64, 0.0, 1.5].iter().enumerate() {
            let entry = lower + 3.0 * k as f64;
            bands.push_str(&format!(
                "{entry},{},0,{},0.3,-0.2,0.1,0.05,-0.05,0.02,5,4,{z}\n",
                entry + 3.0,
                k % 2
            ));
        }
    }
    work.write("bands.csv", &bands);
    let table = work
        .predict("bands.csv", &[])
        .unwrap_or_else(|e| panic!("linear-PC log-scale model failed to predict band rows: {e}"));
    assert_eq!(csv_column(&table, "survival_prob").len(), 18);
}

/// gam#2904: a SAS survival location-scale fit selects the link shape together
/// with ρ by the LAML, as auxiliary coordinates of one certified outer. The truth
/// is a Weibull AFT, whose log-time residual law is the skewed Gumbel minimum and
/// not the Gaussian that the default SAS seed `(ε, log δ) = (0, 0)` encodes, so the
/// outer has a shape gradient to follow. Inert shape axes would save the seed
/// bitwise.
#[test]
fn survival_location_scale_sas_link_shape_is_selected_by_the_outer_2904() {
    gam_runtime::test_support::install_diagnostic_logger();
    let mut rows = String::from("entry,exit,event,x\n");
    let n = 240usize;
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    for i in 0..n {
        let u = (i as f64 + 0.5) / (n as f64);
        // A low-discrepancy covariate independent of the residual quantile.
        let x = -1.0 + 2.0 * (i as f64 * golden).fract();
        let t = (1.5 + 0.4 * x + 0.6 * (-(1.0 - u).ln()).ln()).exp();
        let event = usize::from(i % 5 != 0);
        rows.push_str(&format!("0,{t:.6},{event},{x:.6}\n"));
    }
    let seed = match parse_config_survival_inverse_link(SurvivalInverseLinkInput {
        link: Some("sas"),
        mixture_rho: None,
        sas_init: None,
        beta_logistic_init: None,
        survival_distribution: "gaussian",
    })
    .expect("default survival SAS link")
    {
        InverseLink::Sas(state) => state,
        _ => panic!("survival --link sas did not parse to an SAS link"),
    };
    let saved = Workspace::new(&rows)
        .fit_request(
            "Surv(entry, exit, event) ~ 1 + x",
            r#"{"survival_likelihood":"location-scale","link":"sas","time_degree":3,"time_num_internal_knots":6}"#,
        )
        .unwrap_or_else(|e| panic!("SAS survival location-scale fit failed: {e}"));
    // A survival fit persists its fitted link in the payload's `link`, the field
    // survival predict resolves; `resolved_inverse_link` answers `None` for every
    // survival family.
    let fitted = match saved.link.as_ref() {
        Some(InverseLink::Sas(state)) => *state,
        _ => panic!("a survival --link sas fit saved a non-SAS inverse link"),
    };
    assert!(
        fitted.epsilon.is_finite() && fitted.log_delta.is_finite(),
        "fitted SAS shape is not finite: epsilon={}, log_delta={}",
        fitted.epsilon,
        fitted.log_delta
    );
    assert!(
        fitted.epsilon.to_bits() != seed.epsilon.to_bits()
            || fitted.log_delta.to_bits() != seed.log_delta.to_bits(),
        "the certified outer left the SAS shape at its seed (epsilon={}, log_delta={})",
        fitted.epsilon,
        fitted.log_delta
    );
}

/// pyGAM audit G2 / DOC-5: `gam partial-effect` writes the partial effect that
/// `Model.partial_dependence` returns, from the same Rust function: a smooth's
/// curve with pointwise intervals inside a wider simultaneous band, and a factor
/// term's per-level effects on a labelled `--grid` given in any level order.
#[test]
fn cli_partial_effect_writes_bands_and_labelled_factor_levels() {
    let mut csv = String::from("y,x,g\n");
    let mut state = 0x6232_0000_0000_0001_u64;
    let levels = [("a", 0.0), ("b", 1.0), ("c", -0.5)];
    for row in 0..240 {
        let x = (row as f64 + 0.5) / 240.0;
        let (label, shift) = levels[row % 3];
        let noise = (gam::utils::splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        let y = (std::f64::consts::TAU * x).sin() + shift + 0.4 * noise;
        csv.push_str(&format!("{y},{x},{label}\n"));
    }
    let work = Workspace::new(&csv);
    work.fit("y ~ s(x) + g", &[]).expect("fit");
    let model = work.path("model.json");
    let effect_of = |arguments: &[&str]| {
        run_cli(&[&["partial-effect", model.as_str(), "--term"][..], arguments].concat())
    };

    let curve_path = work.path("s_x.json");
    effect_of(&["s(x)", "--n-points", "40", "--out", &curve_path])
    .unwrap_or_else(|e| panic!("partial-effect s(x) failed: {e}"));
    let curve: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&curve_path).unwrap_or_else(|e| panic!("read json: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse json: {e}"));
    assert_eq!(curve["term"], "s(x)");
    assert_eq!(curve["axes"], serde_json::json!(["x"]));
    assert_eq!(curve["scale"], "linear_predictor");
    assert_eq!(curve["simulations"], 7600);
    let series = |name: &str| -> Vec<f64> {
        curve[name]
            .as_array()
            .unwrap_or_else(|| panic!("{name} must be an array"))
            .iter()
            .map(|v| v.as_f64().expect("number"))
            .collect()
    };
    let (fit, lower, upper) = (series("fit"), series("lower"), series("upper"));
    let (sim_lower, sim_upper) = (series("simultaneous_lower"), series("simultaneous_upper"));
    assert_eq!(fit.len(), 40);
    for i in 0..40 {
        assert!(sim_lower[i] < lower[i] && lower[i] < fit[i], "row {i}");
        assert!(fit[i] < upper[i] && upper[i] < sim_upper[i], "row {i}");
    }
    let pointwise = curve["pointwise_critical"].as_f64().expect("number");
    let simultaneous = curve["simultaneous_critical"].as_f64().expect("number");
    assert!(simultaneous > pointwise, "{simultaneous} <= {pointwise}");

    let grid = work.write("levels.csv", "g\nc\na\nb\n");
    let levels_path = work.path("g.csv");
    effect_of(&["g", "--grid", &grid, "--out",
        &levels_path,
    ])
    .unwrap_or_else(|e| panic!("partial-effect g failed: {e}"));
    let table = fs::read_to_string(&levels_path).unwrap_or_else(|e| panic!("read csv: {e}"));
    let mut lines = table.lines();
    assert_eq!(
        lines.next(),
        Some("g,fit,se,lower,upper,simultaneous_lower,simultaneous_upper")
    );
    let rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
    assert_eq!(
        rows.iter().map(|row| row[0]).collect::<Vec<_>>(),
        ["c", "a", "b"],
        "rows follow the caller's grid order"
    );
    let effect = |row: &[&str]| row[1].parse::<f64>().expect("number");
    let (c, a, b) = (effect(&rows[0]), effect(&rows[1]), effect(&rows[2]));
    assert!(((b - a) - 1.0).abs() < 0.2, "b - a = {}", b - a);
    assert!(((c - a) + 0.5).abs() < 0.2, "c - a = {}", c - a);

    work.write("levels.csv", "g\nd\n");
    let unknown = effect_of(&["g", "--grid", &grid])
    .expect_err("an unknown level must be refused");
    assert!(unknown.contains('d'), "{unknown}");
    let wrong_axis = work.write("wrong_axis.csv", "x\n0.5\n");
    effect_of(&["g", "--grid", &wrong_axis])
    .expect_err("a grid must name exactly the term's axes");
    let bad_out = work.path("s_x.txt");
    let error = effect_of(&["s(x)", "--out", &bad_out])
    .expect_err("an --out that is neither .csv nor .json must be refused");
    assert!(error.contains(".csv or .json"), "{error}");
    effect_of(&["s(nope)"])
        .expect_err("an unknown term must be refused");
    assert!(
        parse_cli(&[
            "partial-effect", &model, "--term", "s(x)", "--n-points", "5", "--grid", &grid,
        ])
        .is_err(),
        "--grid conflicts with --n-points"
    );
}
